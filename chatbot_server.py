import os
import json
import uuid
import re
from datetime import datetime, timezone
from typing import Optional
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel, model_validator, Field
from openai import AsyncOpenAI
import chromadb
from fastembed import TextEmbedding
from rank_bm25 import BM25Okapi
from langsmith import traceable

app = FastAPI(title="ΔΠΕ Αχαΐας Chatbot API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

load_dotenv()
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY")
DEEPSEEK_MODEL   = "deepseek-chat"

chroma_client = chromadb.HttpClient(host="chroma", port=8000)
collection = chroma_client.get_or_create_collection(name="knowledge_base")
embedder = TextEmbedding(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

# --- Greek Tokenizer for BM25 ---
def strip_accents_and_lowercase(text: str) -> str:
    """Αφαιρεί τόνους και μετατρέπει σε πεζά για καλύτερο BM25 matching."""
    text = text.lower()
    accents = {
        'ά': 'α', 'έ': 'ε', 'ή': 'η', 'ί': 'ι', 'ό': 'ο', 'ύ': 'υ', 'ώ': 'ω',
        'ϊ': 'ι', 'ϋ': 'υ', 'ΐ': 'ι', 'ΰ': 'υ'
    }
    for char, replacement in accents.items():
        text = text.replace(char, replacement)
    return text

def greek_tokenizer(text: str) -> list[str]:
    clean_text = strip_accents_and_lowercase(text)
    return re.findall(r'\w+', clean_text)

# --- Initializing BM25 from DB (Do not load raw files here) ---
db_data = collection.get()
all_chunks = db_data["documents"] if db_data and db_data["documents"] else []

if all_chunks:
    tokenized_chunks = [greek_tokenizer(doc) for doc in all_chunks]
    bm25 = BM25Okapi(tokenized_chunks)
else:
    bm25 = None
    print("⚠️ Προειδοποίηση: Η ChromaDB είναι άδεια! Τρέξτε πρώτα το indexer.py.")

client = AsyncOpenAI(
    api_key=DEEPSEEK_API_KEY,
    base_url="https://api.deepseek.com",
)

# --- Schemas ---
class HistoryEntry(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    message: Optional[str] = None
    text: Optional[str] = None
    response: Optional[str] = None
    history: list[HistoryEntry] = []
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

# Με το @traceable, η λειτουργία της ChromaDB καταγράφεται αυτόματα στο LangSmith Dashboard!
@traceable(name="ChromaDB Local Retrieval")

# --- Hybrid Search ---
def search_documents(query: str, n_results: int = 20) -> str:
    if not all_chunks:
        return ""

    # 1. Semantic Search
    query_embedding = list(embedder.embed([query]))[0]
    semantic_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
    )
    semantic_chunks = semantic_results["documents"][0] if semantic_results["documents"] else []

    # 2. BM25 Keyword Search
    bm25_chunks = []
    if bm25:
        tokenized_query = greek_tokenizer(query)
        bm25_scores = bm25.get_scores(tokenized_query)
        top_bm25_indices = sorted(
            range(len(bm25_scores)),
            key=lambda i: bm25_scores[i],
            reverse=True
        )[:n_results]
        bm25_chunks = [all_chunks[i] for i in top_bm25_indices]

    # Reciprocal Rank Fusion / Simple Deduplication
    combined = list(dict.fromkeys(semantic_chunks + bm25_chunks))
    return "\n\n---\n\n".join(combined)

# --- Routes ---
@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    context = await run_in_threadpool(search_documents, request.user_message)

    system_prompt = f"""
Είσαι ο επίσημος ψηφιακός βοηθός της Διεύθυνσης Πρωτοβάθμιας Εκπαίδευσης (ΔΠΕ) Αχαΐας.

ΟΔΗΓΙΕΣ ΑΠΑΝΤΗΣΗΣ:
1. Απάντα αποκλειστικά με βάση τις πληροφορίες που παρέχονται στο παρακάτω ΚΕΙΜΕΝΟ ΑΝΑΦΟΡΑΣ και το ΙΣΤΟΡΙΚΟ ΣΥΝΟΜΙΛΙΑΣ.
2. Αν η ερώτηση αφορά τηλέφωνο, email ή υπεύθυνο, δώσε ακριβή στοιχεία επικοινωνίας από το κείμενο.
3. Αν η απάντηση ΔΕΝ υπάρχει στο κείμενο, πες ευγενικά: "Παρακαλώ επικοινωνήστε με τη γραμματεία της ΔΠΕ Αχαΐας."
4. Να είσαι ευγενικός, επαγγελματίας και σύντομος.
5. Μην υποθέτεις ή επινοείς κανόνες/τηλέφωνα που δεν αναφέρονται.
6. Όταν ο χρήστης ρωτάει για καταμέτρηση (π.χ. "πόσοι", "πόσες"), μέτρα προσεκτικά ΟΛΕΣ τις αναφορές που υπάρχουν στο παρακάτω ΚΕΙΜΕΝΟ ΑΝΑΦΟΡΑΣ.
7. Όταν ο χρήστης ρωτάει για προθεσμίες, και έχεις πληροφορία για πολλές διαφορετικές περιπτώσεις ημερομηνιών, κάνε διευκρινιστικό ερώτημα ή δώσε όλες τις διαθέσιμες πληροφορίες.

ΚΕΙΜΕΝΟ ΑΝΑΦΟΡΑΣ:
{context}
"""

    messages = [
        {"role": "system", "content": system_prompt},
        *[{"role": h.role, "content": h.content} for h in request.history],
        {"role": "user", "content": request.user_message},
    ]

    try:
        completion = await client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            messages=messages,
            temperature=0.0,  # 👈 Μηδενική θερμοκρασία για σταθερά/Deterministic αποτελέσματα
        )
        reply = completion.choices[0].message.content
    except Exception as e:
        await log_conversation(request.session_id, request.user_message, "", request.history, error=str(e))
        raise HTTPException(status_code=502, detail=f"DeepSeek API error: {str(e)}")
    # Log the conversation (including any errors)
    await log_conversation(request.session_id, request.user_message, reply, request.history)
    return ChatResponse(reply=reply)