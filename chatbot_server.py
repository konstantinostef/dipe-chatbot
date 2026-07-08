
from pydantic import BaseModel, model_validator, Field
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, model_validator
from datetime import datetime, timezone
from openai import AsyncOpenAI
from typing import Optional
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi
import chromadb
from fastembed import TextEmbedding
import uuid
import json
import os

app = FastAPI(title="DeepSeek Chatbot API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict to your UI's domain in production
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Configuration ---
load_dotenv()
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY")
DEEPSEEK_MODEL   = "deepseek-chat"   # or "deepseek-reasoner" for DeepSeek-R1
chroma_client = chromadb.HttpClient(host="chroma", port=8000)
collection = chroma_client.get_or_create_collection(name="knowledge_base")
embedder = TextEmbedding(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
# Φόρτωσε όλα τα chunks μία φορά at startup
all_chunks = collection.get()["documents"]
tokenized_chunks = [doc.split() for doc in all_chunks]
bm25 = BM25Okapi(tokenized_chunks)

client = AsyncOpenAI(
    api_key  = DEEPSEEK_API_KEY,
    base_url = "https://api.deepseek.com",
)

# --- Schemas ---
class HistoryEntry(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message:    Optional[str] = None
    text:       Optional[str] = None
    response:   Optional[str] = None
    history:    list[HistoryEntry] = []
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))

    @model_validator(mode="after")
    def require_one_input_field(self):
        if not (self.message or self.text or self.response):
            raise ValueError("Request must include a 'message', 'text', or 'response' field.")
        return self

    @property
    def user_message(self) -> str:
        return self.message or self.text or self.response


class ChatResponse(BaseModel):
    reply: str

LOG_FILE = "/app/logs/conversations.jsonl"  # inside the container

async def log_conversation(session_id: str, user_message: str, bot_reply: str, history: list, error: str = None):
    entry = {
        "timestamp":      datetime.now(timezone.utc).isoformat(),
        "session_id":     session_id,
        "user_message":   user_message,
        "bot_reply":      bot_reply,
        "history_length": len(history),
        "error":          error,
    }
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

def search_documents(query: str, n_results: int = 3) -> str:
    # --- Semantic search (ό,τι έχεις ήδη) ---
    query_embedding = list(embedder.embed([query]))[0]
    semantic_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
    )
    semantic_chunks = semantic_results["documents"][0]

    # --- BM25 keyword search ---
    tokenized_query = query.split()
    bm25_scores = bm25.get_scores(tokenized_query)
    top_bm25_indices = sorted(
        range(len(bm25_scores)),
        key=lambda i: bm25_scores[i],
        reverse=True
    )[:n_results]
    bm25_chunks = [all_chunks[i] for i in top_bm25_indices]

    # --- Συνδύασε και αφαίρεσε διπλότυπα ---
    combined = list(dict.fromkeys(semantic_chunks + bm25_chunks))
    return "\n\n".join(combined)

# --- Routes ---
@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    context = search_documents(request.user_message)

    messages = [
        {"role": "system", "content": f"""
            Είσαι ένας βοηθός που απαντά σε ερωτήσεις βασισμένος ΜΟΝΟ στα παρακάτω κείμενα.
            Αν η απάντηση δεν βρίσκεται στα κείμενα, πες ότι δεν γνωρίζεις. Για την απάντηση χρησιμοποίησε και τα δεδομένα που υπάρχουν στο ιστορικό της συνομιλίας ακόμα και αν δεν υπάρχει κάτι στο retrieval.
            Απάντησε πάντοτε στα ελληνικά.

            Κείμενα:
            {context}
        """},
        *[{"role": h.role, "content": h.content} for h in request.history],
        {"role": "user", "content": request.user_message},
    ]

    try:
        completion = await client.chat.completions.create(
            model    = DEEPSEEK_MODEL,
            messages = messages,
        )
        reply = completion.choices[0].message.content
    except Exception as e:
        # Log the error and return a user-friendly message
        error_msg = f"DeepSeek API error: {str(e)}"
        await log_conversation(request.session_id, request.user_message, "", request.history, error=error_msg)
        raise HTTPException(status_code=502, detail=f"DeepSeek API error: {str(e)}")
    # Log the conversation (including any errors)
    await log_conversation(request.session_id, request.user_message, reply, request.history)
    return ChatResponse(reply=reply)


@app.get("/health")
async def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("chatbot_server:app", host="0.0.0.0", port=5000, reload=True)
