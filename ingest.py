# -*- coding: utf-8 -*-
"""
hyde_ingest.py
--------------
INGESTION step for a HyDE-based RAG chatbot.

What this does:
1. Loads a PDF, page by page (so every chunk keeps a real page number).
2. Splits each page into overlapping text chunks.
3. While splitting, tries to detect clause numbers (e.g. "12.4") and
   sub-point labels (e.g. "(a)", "(b)", "(iii)") using regex, and attaches
   them as metadata -- so later, citations don't depend on the LLM
   "noticing" them in plain text.
4. Embeds every chunk and stores it in a Chroma vector database.

NOTE on HyDE: HyDE does NOT change this ingestion step at all. HyDE only
changes how the QUERY is formed at retrieval time (see hyde_chatbot.py).
Ingestion here is a completely normal embed-and-store pipeline.

Run this once whenever your source PDF changes:
    python hyde_ingest.py
"""

import re
import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

PDF_PATH = "./docs/mes_rag_project.pdf"   # <-- change to your actual PDF filename
CHROMA_PATH = "./chroma_db_hyde"          # separate DB so it doesn't clash with other experiments

# Regex patterns to spot clause numbers and sub-point labels in raw text.
# Adjust these if your document's numbering style is different.
CLAUSE_PATTERN = re.compile(r"\b(\d{1,2}(?:\.\d{1,2}){0,3})\b")          # e.g. 12, 12.4, 12.4.1
SUBPOINT_PATTERN = re.compile(r"\(([a-zA-Z]|[ivxIVX]{1,4})\)")           # e.g. (a) (b) (iii)


def extract_clause_and_subpoint(text: str):
    """
    Best-effort extraction of the first clause number and sub-point label
    found in a chunk of text. Returns (clause_number_or_None, subpoint_or_None).
    """
    clause_match = CLAUSE_PATTERN.search(text)
    subpoint_match = SUBPOINT_PATTERN.search(text)

    clause = clause_match.group(1) if clause_match else None
    subpoint = subpoint_match.group(1) if subpoint_match else None

    return clause, subpoint


def build_vector_store():
    print(f"Loading PDF from: {PDF_PATH}")

    # PyPDFLoader returns one Document per PAGE, with metadata={"page": <0-indexed>, ...}
    loader = PyPDFLoader(PDF_PATH)
    pages = loader.load()
    print(f"Loaded {len(pages)} pages.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=120,
        separators=["\n\n", "\n", ". ", " "],
    )

    all_chunks = []

    for page_doc in pages:
        page_number = page_doc.metadata.get("page", -1) + 1  # convert to 1-indexed for humans
        page_chunks = splitter.split_text(page_doc.page_content)

        for chunk_text in page_chunks:
            clause, subpoint = extract_clause_and_subpoint(chunk_text)

            metadata = {
                "page": page_number,
                "clause": clause if clause else "N/A",
                "subpoint": subpoint if subpoint else "N/A",
            }

            all_chunks.append({"text": chunk_text, "metadata": metadata})

    print(f"Created {len(all_chunks)} chunks.")

    print("Loading embedding model (BAAI/bge-base-en-v1.5)...")
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-base-en-v1.5")

    print("Embedding and storing chunks in Chroma...")
    texts = [c["text"] for c in all_chunks]
    metadatas = [c["metadata"] for c in all_chunks]

    vector_store = Chroma.from_texts(
        texts=texts,
        embedding=embeddings,
        metadatas=metadatas,
        persist_directory=CHROMA_PATH,
    )

    print(f"Done. Vector store saved at: {CHROMA_PATH}")
    return vector_store


if __name__ == "__main__":
    if not os.path.exists(PDF_PATH):
        print(f"ERROR: PDF not found at '{PDF_PATH}'. Update PDF_PATH at the top of this file.")
    else:
        build_vector_store()