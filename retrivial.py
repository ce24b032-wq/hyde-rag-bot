# -*- coding: utf-8 -*-
"""
hyde_chatbot.py
---------------
RETRIEVAL + CHAT step for a HyDE-based RAG chatbot.

HyDE (Hypothetical Document Embeddings) — the core idea:
    A user's QUESTION ("what are the safety measures for ladders?") and the
    document's actual ANSWER text ("every ladder shall be securely fixed...")
    are phrased very differently. Embedding models compare phrasing as much
    as meaning, so a question-shaped embedding and an answer-shaped chunk
    don't always land close together in vector space — this hurts recall.

    HyDE's fix:
    1. Ask an LLM to write a *hypothetical* answer to the question — it does
       NOT need to be factually correct, it just needs to be written in the
       STYLE of a real answer/document passage.
    2. Embed that hypothetical answer (NOT the raw question).
    3. Use that embedding to search the real vector store.
    4. Retrieve the REAL chunks that come back, and answer the question
       using only those real chunks (never the hypothetical text itself —
       that's just a search aid, and is discarded immediately after).

Run:
    python hyde_chatbot.py
"""

import os

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

CHROMA_PATH = "./chroma_db_hyde"

embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-base-en-v1.5")

vector_store = Chroma(
    persist_directory=CHROMA_PATH,
    embedding_function=embeddings,
)

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.environ["GROQ_API_KEY"],
)

# --- Step 1 prompt: generate the HYPOTHETICAL answer (used only for search) ---
hyde_prompt = ChatPromptTemplate.from_template("""
Write a short passage that would plausibly answer the question below, as if
it were an excerpt from a formal contractor/safety-regulations document.
Write in a formal, clause-style tone similar to legal or safety documents.
Do NOT mention that this is hypothetical. Do NOT add disclaimers.
It does not need to be factually accurate — it only needs to be phrased the
way a real answer in such a document would be phrased, so it can be used to
search for similar real passages.

Question: {question}

Passage:
""")

# --- Step 2 prompt: generate the REAL answer, grounded only in retrieved context ---
answer_prompt = ChatPromptTemplate.from_template("""
You are an expert assistant. Answer the question using ONLY the context
provided below. The context is split into blocks marked
"--- Begin Page X ---" / "--- End Page X ---", each optionally followed by
a clause/sub-point reference.

Rules:
- Answer in bullet points whenever the source lists multiple items.
- After EVERY bullet or fact, cite where it came from: (Page X)
- If a clause number and/or sub-point label is shown for that block, include
  it in the citation exactly as written, e.g. (Page X, Clause 12.4(c))
- Never invent a page, clause, or sub-point label not present in the context.
- If the answer is not found in the context, say:
  "I don't have enough information to answer this."

Context:
{context}

Question: {question}

Answer:
""")

chat_history = []


def generate_hypothetical_answer(question: str) -> str:
    """Step 1 of HyDE: ask the LLM for a plausible (not necessarily correct)
    answer, purely to get text that embeds closer to real document chunks."""
    chain = hyde_prompt | llm
    response = chain.invoke({"question": question})
    return response.content


def hyde_retrieve(question: str, k: int = 4):
    """
    Full HyDE retrieval:
    1. Generate a hypothetical answer.
    2. Embed it.
    3. Use that embedding (not the raw question's embedding) to search Chroma.
    4. Return the REAL chunks found, with their metadata.
    """
    hypothetical_answer = generate_hypothetical_answer(question)

    # Embed the hypothetical answer using the same embedding model used at ingestion
    hyde_vector = embeddings.embed_query(hypothetical_answer)

    # Search Chroma using that vector directly (not a text-based search)
    results = vector_store.similarity_search_by_vector(hyde_vector, k=k)

    contexts = []
    for doc in results:
        contexts.append({
            "text": doc.page_content,
            "page": doc.metadata.get("page", "N/A"),
            "clause": doc.metadata.get("clause", "N/A"),
            "subpoint": doc.metadata.get("subpoint", "N/A"),
        })

    return contexts


def build_context_block(ctx: dict) -> str:
    """Formats one retrieved chunk into a clearly-bounded block for the prompt."""
    ref_bits = []
    if ctx["clause"] != "N/A":
        ref_bits.append(f"Clause {ctx['clause']}")
    if ctx["subpoint"] != "N/A":
        ref_bits.append(f"Sub-point ({ctx['subpoint']})")
    ref_line = f" [{', '.join(ref_bits)}]" if ref_bits else ""

    return (
        f"--- Begin Page {ctx['page']}{ref_line} ---\n"
        f"{ctx['text']}\n"
        f"--- End Page {ctx['page']} ---\n\n"
    )


def ask(question: str):
    contexts = hyde_retrieve(question)

    if not contexts:
        print("No relevant context found.")
        return

    combined_context = ""
    for ctx in contexts:
        block = build_context_block(ctx)
        if len(combined_context) + len(block) > 8000:
            break
        combined_context += block

    chain = answer_prompt | llm
    response = chain.invoke({
        "context": combined_context,
        "question": question,
    })

    answer = response.content
    chat_history.append({"question": question, "answer": answer})

    print("\n" + "=" * 80)
    print("Answer:\n")
    print(answer)

    print("\nSources:")
    for ctx in contexts:
        print(f"  - Page {ctx['page']}", end="")
        if ctx["clause"] != "N/A":
            print(f", Clause {ctx['clause']}", end="")
        if ctx["subpoint"] != "N/A":
            print(f", Sub-point ({ctx['subpoint']})", end="")
        print()
    print("=" * 80)


if __name__ == "__main__":
    print("HyDE Chatbot ready! Type 'exit' to quit, 'history' to see past Q&A.\n")

    while True:
        query = input("\nYou: ").strip()

        if not query:
            continue
        if query.lower() == "exit":
            print("Goodbye!")
            break
        if query.lower() == "history":
            if not chat_history:
                print("No history yet.")
            for i, h in enumerate(chat_history):
                print(f"\nQ{i+1}: {h['question']}")
                print(f"A{i+1}: {h['answer'][:200]}...")
            continue

        ask(query)