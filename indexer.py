# -*- coding: utf-8 -*-
import os
import hashlib
from pathlib import Path
import chromadb
from fastembed import TextEmbedding
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from pypdf import PdfReader
from sync_grafis import sync_from_grafis
import docx2txt

DOCS_DIR      = "./docs"
COLLECTION    = "knowledge_base"
EMBED_MODEL   = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
CHUNK_SIZE = 600       # Μικρότερα chunks δίνουν ακριβέστερο retrieval για τηλέφωνα/ονόματα
CHUNK_OVERLAP = 100    # Επικάλυψη για να μην χάνεται το context

embedder      = TextEmbedding(model_name=EMBED_MODEL)
chroma_client = chromadb.HttpClient(host="chroma", port=8000)
collection    = chroma_client.get_or_create_collection(name=COLLECTION)

header_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#", "section"), ("##", "subsection"), ("###", "topic")],
    strip_headers=False,  # True - removes header text from chunks | False - keeps it as part of the chunk content
)

char_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE, 
    chunk_overlap=CHUNK_OVERLAP, 
    separators=["\n\n", "\n", ". ", " ", ""],  # Προσθήκη ". " για προστασία προτάσεων
    # Για docx με πίνακες, χρησιμοποιούμε ειδικό splitter
)

# Ειδικός splitter για structured data (πίνακες, λίστες)
structured_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", " | ", " ", ""],  # " | " προστατεύει κελιά πίνακα
)

def file_hash(filepath: str) -> str:
    """MD5 hash of the file content so that we can detect changes and avoid re-indexing unchanged files."""
    with open(filepath, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()

def get_stored_hash(filename: str) -> str | None:
    """Retrieve the hash we stored last time we indexed this file."""
    result = collection.get(where={"source": filename}, limit=1)
    if result["ids"]:
        return result["metadatas"][0].get("file_hash")
    return None

def delete_file_chunks(filename: str):
    existing = collection.get(where={"source": filename})
    if existing["ids"] and len(existing["ids"]) > 0:
        collection.delete(ids=existing["ids"])
        print(f"  > Deleted {len(existing['ids'])} old chunks.")

def extract_and_chunk(filepath: str) -> list[str]:
    if filepath.endswith(".pdf"):
        reader = PdfReader(filepath)
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        return char_splitter.split_text(text)
    elif filepath.endswith(".docx"):
        try:
            text = docx2txt.process(filepath)
            
            if not text or not text.strip():
                return []
            
            # Αν το κείμενο έχει πολλά " | " (πίνακες), χρησιμοποιούμε structured splitter
            if text.count(" | ") > 5:
                return structured_splitter.split_text(text)
            else:
                return char_splitter.split_text(text)
            
        except Exception as e:
            print(f"  ⚠️ Σφάλμα ανάγνωσης .docx '{filepath}': {e}")
            return []
    else:  # .md or .txt
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read()
        if filepath.endswith(".md"):
            # Split by headers first, then by size
            header_chunks = header_splitter.split_text(text)
            chunks = []
            for hchunk in header_chunks:
                sub = char_splitter.split_text(hchunk.page_content)
                chunks.extend(sub)
            return chunks
        return char_splitter.split_text(text)

def make_chunk_id(rel_path: str, index: int) -> str:
    # Καθαρισμός του path για ασφαλές ID
    clean_id = rel_path.replace("\\", "/").replace(" ", "_")
    return f"{clean_id}::chunk{index}"

def index_documents():
    docs_path = Path(DOCS_DIR)
    file_paths = []

    # --- Αλλαγή: Αναδρομική σάρωση υποφακέλων με os.walk ---
    for root, dirs, files in os.walk(docs_path):
        for file in files:
            if file.startswith("~$"):
                continue  # Παράλειψη προσωρινών αρχείων Word
            if file.endswith((".pdf", ".txt", ".md", ".docx")):
                full_path = Path(root) / file
                file_paths.append(full_path)

    print(f"📂 Βρέθηκαν {len(file_paths)} αρχεία προς επεξεργασία στους υποφακέλους.")

    if not file_paths:
        print("No documents found.")
        return

    # Κρατάμε το σχετικό path (relative path) ως αναγνωριστικό (π.χ. "adeies/kanonikes.md")
    indexed_rel_paths = set(str(p.relative_to(docs_path)).replace("\\", "/") for p in file_paths)

    # --- Cleanup: remove chunks for deleted/renamed files ---
    all_indexed = collection.get()
    stored_sources = set(m.get("source") for m in all_indexed["metadatas"])
    for orphan in stored_sources - indexed_rel_paths:
        print(f" Removing orphaned file: {orphan}")
        delete_file_chunks(orphan)

# --- Index new or changed files only ---
    for filepath in file_paths:
        # Σχετική διαδρομή από τον φάκελο docs
        rel_path = str(filepath.relative_to(docs_path)).replace("\\", "/")
        
        # Εξαγωγή ονόματος υποφακέλου/κατηγορίας (αν υπάρχει)
        parts = rel_path.split("/")
        category = parts[0] if len(parts) > 1 else "general"

        current_hash = file_hash(str(filepath))
        stored_hash  = get_stored_hash(rel_path)

        if current_hash == stored_hash:
            print(f" 🟢 Unchanged: {rel_path} — skipping.")
            continue

        print(f" 🔄 {'Updating' if stored_hash else 'Indexing'}: {rel_path} (Category: {category})")
        delete_file_chunks(rel_path)

        chunks = extract_and_chunk(str(filepath))
        print(f"  > {len(chunks)} chunks")

        if not chunks:
            continue

        embeddings = list(embedder.embed(chunks))

        collection.upsert(
            ids        = [make_chunk_id(rel_path, i) for i in range(len(chunks))],
            embeddings = embeddings,
            documents  = chunks,
            metadatas  = [{
                "source": rel_path,
                "category": category,
                "file_hash": current_hash
            } for _ in chunks],
        )
        print(f"  ✅ Done.")

    print(f"\n📊 Total chunks in DB: {collection.count()}")

def sync_and_index():
    print("🔄 Έναρξη συγχρονισμού εγγράφων...")
    try:
        sync_from_grafis() # Κατεβάζει τα τελευταία αρχεία
        print("✅ Ο συγχρονισμός ολοκληρώθηκε.")
    except Exception as e:
        print(f"⚠️ Αποτυχία συγχρονισμού: {e}. Συνέχιση με τα τοπικά αρχεία.")

    # Στη συνέχεια τρέχει ο κανονικός σου indexer
    index_documents()

if __name__ == "__main__":
    sync_and_index()