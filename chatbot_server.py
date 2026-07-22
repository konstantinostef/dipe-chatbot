import os
import json
import uuid
import re
import numpy as np
from datetime import datetime, timezone
from typing import Optional
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Header, Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel, model_validator, Field
from openai import AsyncOpenAI
import chromadb
from fastembed import TextEmbedding
from rank_bm25 import BM25Okapi
from langsmith import traceable
import logging
from logging.handlers import RotatingFileHandler
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from starlette.requests import Request
from fastapi.responses import JSONResponse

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
all_categories = (
    [m.get("category", "general") for m in db_data["metadatas"]]
    if db_data and db_data["metadatas"] else []
)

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

# --- Category classification (centroid-based) ---
# Add/edit example questions here to improve accuracy for each category.
CATEGORY_EXAMPLES = {
    "contact": [
        "Ποιο είναι το τηλέφωνο επικοινωνίας της υπηρεσίας;",
        "Με ποιόν θα μιλήσω για ειδική αγωγή;",
        "Ποιες είναι οι ώρες υποδοχής κοινού;",
        "τηλέφωνο επικοινωνίας και email",
    ],
    "employees": [
        "Πόσες άδειες δικαιούμαι;",
        "Εγκύκλιος αποσπάσεων εκπαιδευτικών.",
        "Προθεσμίες για αίτησεις μεταθέσεων.",
        "Ποια δικαιολογητικά καταθέτω για μετάθεση;",
    ],
    "public_services": [
        "Πώς εκδίδεται ένα πιστοποιητικό;",
        "Ποια δικαιολογητικά χρειάζονται για αίτημα;",
        "Πώς καταθέτω αίτηση στην υπηρεσία;",
    ],
    "school_units": [
        "Ποιες είναι οι σχολικές μονάδες της περιοχής;",
        "Στοιχεία επικοινωνίας ενός σχολείου.",
        "Ωράριο λειτουργίας σχολικής μονάδας.",
    ],
    "students": [
        "διαδικασία εγγραφής μαθητή;",
        "δικαιολογητικά για εγγραφή στο δημοτικό;",
        "διαδικασία μεταγραφής μαθητή σε άλλο σχολείο;",
        "παράλληλη στήριξη μαθητή",
    ],
}

CATEGORY_CONFIDENCE_THRESHOLD = 0.4  # below this, we search all categories instead of guessing

def _build_category_centroids() -> dict:
    centroids = {}
    for category, examples in CATEGORY_EXAMPLES.items():
        vectors = list(embedder.embed(examples))
        centroids[category] = np.mean(vectors, axis=0)
    return centroids

CATEGORY_CENTROIDS = _build_category_centroids()

def _cosine_similarity(a, b) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

def classify_category(query: str) -> Optional[str]:
    """Returns the best-matching category, or None if no category is a confident match."""
    query_vector = list(embedder.embed([query]))[0]
    scores = {cat: _cosine_similarity(query_vector, centroid) for cat, centroid in CATEGORY_CENTROIDS.items()}
    best_category = max(scores, key=scores.get)
    print(f"Kατηγορία που βρέθηκε '{best_category}' με βαθμολογία {scores[best_category]:.3f} \n")
    if scores[best_category] < CATEGORY_CONFIDENCE_THRESHOLD:
        return None
    print(f"Κατηγορία '{best_category}' επιλέχθηκε για αναζήτηση.\n")
    return best_category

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

# --- Log Rotation Setup ---
LOG_FILE = "/app/logs/conversations.jsonl"
MAX_BYTES = 10 * 1024 * 1024  # 10 MB
BACKUP_COUNT = 5

# Δημιουργία rotating logger
conversation_logger = logging.getLogger("conversations")
conversation_logger.setLevel(logging.INFO)
conversation_logger.propagate = False  # Να μην πάει στο root logger

handler = RotatingFileHandler(
    LOG_FILE, 
    maxBytes=MAX_BYTES, 
    backupCount=BACKUP_COUNT,
    encoding="utf-8"
)
handler.setFormatter(logging.Formatter('%(message)s'))
conversation_logger.addHandler(handler)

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
    conversation_logger.info(json.dumps(entry, ensure_ascii=False))

# Με το @traceable, η λειτουργία της ChromaDB καταγράφεται αυτόματα στο LangSmith Dashboard!
@traceable(name="ChromaDB Local Retrieval")

# --- Hybrid Search ---
def search_documents(query: str, n_results: int = 20) -> str:
    if not all_chunks:
        return ""
    print(f"🔍 ΕΡΩΤΗΜΑ: {query} \n")
    category = classify_category(query)  # None means: search every category

    # 1. Semantic Search (filtered to the matched category, if confident)
    query_embedding = list(embedder.embed([query]))[0]
    query_kwargs = {
        "query_embeddings": [query_embedding],
        "n_results": n_results,
        "include": ["documents", "distances", "metadatas"],
}
    if category:
        query_kwargs["where"] = {"category": category}
    semantic_results = collection.query(**query_kwargs)
    semantic_chunks = semantic_results["documents"][0] if semantic_results["documents"] else []
    semantic_distances = semantic_results["distances"][0] if semantic_results.get("distances") else []
    print("Semantic Search returned \n")
    print("----------------------------\n")
    for rank, (chunk, distance) in enumerate(zip(semantic_chunks, semantic_distances), start=1):

        preview = chunk

        print(f"  #{rank}  distance={distance:.4f}  {preview}...")


        print(f"*******************************\n")
    print(f"----------------------------\n")
    # 2. BM25 Keyword Search (restricted to the same category, if confident)
    bm25_chunks = []
    if bm25 and tokenized_chunks:
        tokenized_query = greek_tokenizer(query)
        bm25_scores = bm25.get_scores(tokenized_query)
        candidate_indices = range(len(bm25_scores))
        if category:
            candidate_indices = [i for i in candidate_indices if all_categories[i] == category]
        top_bm25_indices = sorted(
            candidate_indices,
            key=lambda i: bm25_scores[i],
            reverse=True
        )[:n_results]
        bm25_chunks = [all_chunks[i] for i in top_bm25_indices]

    # Reciprocal Rank Fusion / Simple Deduplication
    combined = list(dict.fromkeys(semantic_chunks + bm25_chunks))
    return "\n\n---\n\n".join(combined)

# --- Authentication ---
API_SECRET_KEY = os.environ.get("API_SECRET_KEY")
security = HTTPBearer()

async def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)):
    if not API_SECRET_KEY:
        return  # Αν δεν έχει οριστεί key, επιτρέπουμε όλα (για development)
    if credentials.credentials != API_SECRET_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")

# --- Rate Limiting ---
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# --- Custom Rate Limit Error Handler ---
@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(request: Request, exc: RateLimitExceeded):
    return JSONResponse(
        status_code=429,
        content={
            "error": "rate_limit",
            "message": "Έχετε υπερβεί το όριο αιτημάτων. Παρακαλώ περιμένετε 1 λεπτό πριν ξαναδοκιμάσετε.",
            "retry_after": 60  # seconds
        }
    )


# --- Routes ---
@app.post("/chat", response_model=ChatResponse)
@limiter.limit("15/minute")  # Μέγιστο 15 requests ανά λεπτό ανά IP

async def chat(
    request: Request,
    body: ChatRequest,
    token: str = Depends(verify_token)
):
    context = await run_in_threadpool(search_documents, body.user_message)

    system_prompt = f"""
Είσαι ο επίσημος ψηφιακός βοηθός της Διεύθυνσης Πρωτοβάθμιας Εκπαίδευσης (ΔΠΕ) Αχαΐας.

ΟΔΗΓΙΕΣ ΑΠΑΝΤΗΣΗΣ:
1. Απάντα αποκλειστικά με βάση τις πληροφορίες που παρέχονται στο παρακάτω ΚΕΙΜΕΝΟ ΑΝΑΦΟΡΑΣ και το ΙΣΤΟΡΙΚΟ ΣΥΝΟΜΙΛΙΑΣ.
2. Αν η ερώτηση αφορά τηλέφωνο, email ή υπεύθυνο, δώσε ακριβή στοιχεία επικοινωνίας από το κείμενο.
3. Αν η απάντηση ΔΕΝ υπάρχει στο κείμενο, πες ευγενικά: "Σύμφωνα με τις πληροφορίες μου δε μπορώ να απαντήσω σε αυτό. Δοκιμάστε να διατυπώσετε διαφορετικά το ερώτημα."
4. Να είσαι ευγενικός, επαγγελματίας και σύντομος.
5. Μην υποθέτεις ή επινοείς κανόνες/τηλέφωνα που δεν αναφέρονται.
6. Όταν ο χρήστης ρωτάει για καταμέτρηση (π.χ. "πόσοι", "πόσες"), μέτρα προσεκτικά ΟΛΕΣ τις αναφορές που υπάρχουν στο παρακάτω ΚΕΙΜΕΝΟ ΑΝΑΦΟΡΑΣ.
7. Όταν ο χρήστης ρωτάει για προθεσμίες, και έχεις πληροφορία για πολλές διαφορετικές περιπτώσεις ημερομηνιών, κάνε διευκρινιστικό ερώτημα ή δώσε όλες τις διαθέσιμες πληροφορίες.

ΚΕΙΜΕΝΟ ΑΝΑΦΟΡΑΣ:
{context}
"""

    messages = [
        {"role": "system", "content": system_prompt},
        *[{"role": h.role, "content": h.content} for h in body.history],
        {"role": "user", "content": body.user_message},
    ]

    try:
        completion = await client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            messages=messages,
            temperature=0.0,  # 👈 Μηδενική θερμοκρασία για σταθερά/Deterministic αποτελέσματα
        )
        reply = completion.choices[0].message.content
    except Exception as e:
        await log_conversation(body.session_id, body.user_message, "", body.history, error=str(e))
        raise HTTPException(status_code=502, detail=f"DeepSeek API error: {str(e)}")
    # Log the conversation (including any errors)
    await log_conversation(body.session_id, body.user_message, reply, body.history)
    return ChatResponse(reply=reply)
