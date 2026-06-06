import os
import sys
import streamlit as st
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

sys.path.append(os.path.dirname(__file__))

from utils import (
    read_dataframe,
    generate_with_single_input,
    cosine_similarity,
)

st.set_page_config(page_title="RAG Chatbot", page_icon="", layout="wide")

st.title("RAG Bot ")
st.markdown("Ask me anything, and I’ll fetch knowledge from your documents!")

if "docs" not in st.session_state:
    st.session_state.docs = read_dataframe(r"C:\Users\Priyanshu9.Singh\Desktop\courses\RAG\RAG_Bot\streamlit\news_data_dedup.csv")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

corpus = [doc["title"] + " " + doc.get("description", "") for doc in st.session_state.docs]

bm25 = BM25Okapi([doc.split(" ") for doc in corpus])

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
embeddings = model.encode(corpus, convert_to_numpy=True)


def bm25_retrieve(query, top_k=5):
    scores = bm25.get_scores(query.split(" "))
    top_idx = np.argsort(scores)[::-1][:top_k]
    return [st.session_state.docs[i] for i in top_idx]


def hybrid_retrieve(query, top_k=5, k=60):
    bm25_scores = bm25.get_scores(query.split(" "))
    sem_emb = model.encode([query])[0]
    sem_scores = cosine_similarity(sem_emb, embeddings)

    bm25_ranks = np.argsort(np.argsort(-bm25_scores))
    sem_ranks = np.argsort(np.argsort(-sem_scores))

    rrf_scores = 1 / (k + bm25_ranks) + 1 / (k + sem_ranks)
    top_idx = np.argsort(rrf_scores)[::-1][:top_k]
    return [st.session_state.docs[i] for i in top_idx]


def get_llm_answer(query):
    output = generate_with_single_input(prompt=query)
    return output["content"]


def get_rag_answer(query, docs):
    context = "\n\n".join([doc["title"] + ": " + doc.get("description", "") for doc in docs])
    prompt = f"Use the following context to answer:\n\n{context}\n\nQuestion: {query}"
    output = generate_with_single_input(prompt=prompt)
    return output["content"]


with st.sidebar:
    st.title("⚙️ Controls")
    top_k = st.slider("Top-K Documents", 1, 10, 5)
    if st.button("Clear Conversation"):
        st.session_state.chat_history = []

query = st.chat_input("💬 Ask a question")

if query:
    with st.chat_message("user"):
        st.write(query)

    with st.chat_message("assistant"):
        # Simple LLM
        st.markdown("**🔹 Simple LLM Answer:**")
        llm_answer = get_llm_answer(query)
        st.write(llm_answer)

        # BM25 RAG
        st.markdown("**🔹 RAG (BM25):**")
        bm25_docs = bm25_retrieve(query, top_k=top_k)
        bm25_answer = get_rag_answer(query, bm25_docs)
        st.write(bm25_answer)
        with st.expander("📖 Sources (BM25)"):
            for doc in bm25_docs:
                st.write(f"- {doc['title']}")

        # Hybrid RAG
        st.markdown("**🔹 RAG (Hybrid: BM25 + Semantic):**")
        hybrid_docs = hybrid_retrieve(query, top_k=top_k)
        hybrid_answer = get_rag_answer(query, hybrid_docs)
        st.write(hybrid_answer)
        with st.expander("📖 Sources (Hybrid)"):
            for doc in hybrid_docs:
                st.write(f"- {doc['title']}")

        st.session_state.chat_history.append({
            "query": query,
            "llm_answer": llm_answer,
            "bm25_answer": bm25_answer,
            "hybrid_answer": hybrid_answer
        })

if st.session_state.chat_history:
    st.markdown("---")
    st.subheader("📝 Conversation History")
    for turn in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(turn["query"])
        with st.chat_message("assistant"):
            st.markdown("**🔹 Simple LLM Answer:**")
            st.write(turn.get("llm_answer", ""))

            bm25_answer = turn.get("bm25_answer")
            if bm25_answer:
                st.markdown("**🔹 RAG (BM25):**")
                st.write(bm25_answer)

            hybrid_answer = turn.get("hybrid_answer")
            if hybrid_answer:
                st.markdown("**🔹 RAG (Hybrid):**")
                st.write(hybrid_answer)

