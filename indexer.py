# -*- coding: utf-8 -*-
import os
import hashlib
from pathlib import Path
import chromadb
from fastembed import TextEmbedding
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from pypdf import PdfReader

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
    chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, separators=["\n\n", "\n", " ", ""]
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
    if existing["ids"]:
        collection.delete(ids=existing["ids"])
        print(f"  > Deleted {len(existing['ids'])} old chunks.")

def extract_and_chunk(filepath: str) -> list[str]:
    if filepath.endswith(".pdf"):
        reader = PdfReader(filepath)
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        return char_splitter.split_text(text)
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

def make_chunk_id(filename: str, index: int) -> str:
    return f"{filename}::chunk{index}"

def index_documents():
    docs_path = Path(DOCS_DIR)
    files = (
        list(docs_path.glob("*.pdf")) +
        list(docs_path.glob("*.txt")) +
        list(docs_path.glob("*.md"))
    )
    print(files)

    if not files:
        print("No documents found t.")
        return

    indexed_filenames = set(f.name for f in files)

    # --- Cleanup: remove chunks for deleted/renamed files ---
    all_indexed = collection.get()
    stored_sources = set(m.get("source") for m in all_indexed["metadatas"])
    for orphan in stored_sources - indexed_filenames:
        print(f" Removing orphaned file: {orphan}")
        delete_file_chunks(orphan)

    # --- Index new or changed files only ---
    for filepath in files:
        filename  = filepath.name
        current_hash = file_hash(str(filepath))
        stored_hash  = get_stored_hash(filename)

        if current_hash == stored_hash:
            print(f" Unchanged: {filename} — skipping.")
            continue

        print(f"  {'Updating' if stored_hash else 'Indexing'}: {filename}")
        delete_file_chunks(filename)

        chunks = extract_and_chunk(str(filepath))
        print(f"  > {len(chunks)} chunks")

        embeddings = list(embedder.embed(chunks))

        collection.upsert(
            ids        = [make_chunk_id(filename, i) for i in range(len(chunks))],
            embeddings = embeddings,
            documents  = chunks,
            metadatas  = [{"source": filename, "file_hash": current_hash} for _ in chunks],
        )
        print(f"  Done.")

    print(f"\nTotal chunks in DB: {collection.count()}")

if __name__ == "__main__":
    index_documents()