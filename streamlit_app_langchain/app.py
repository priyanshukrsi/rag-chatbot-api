import os
import streamlit as st
import chromadb
from langchain_community.vectorstores import Chroma
from sentence_transformers import SentenceTransformer
from src.utils.utils import (retrieve_context_per_question,
                            show_context,
                            )
from langchain_community.embeddings import HuggingFaceEmbeddings
from src.rag.retreive import retrieve_context_from_chroma
from src.utils.utils import generate_with_single_input

CHROMA_PATH = r"C:\Users\Priyanshu9.Singh\Desktop\courses\RAG\RAG_Bot\priyanshu_personal_chatbot\streamlit_app_langchain\data\chromadb"
COLLECTION_NAME = "my_documents_collection"
EMBEDDER_MODEL = "all-MiniLM-L6-v2"
TOP_K = 5

st.set_page_config(page_title="RAG Bot", page_icon="", layout="wide")

hide_streamlit_style = """
    <style>
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header {visibility: hidden;}
    </style>
"""
st.markdown(hide_streamlit_style, unsafe_allow_html=True)

st.markdown(
    """
    <style>
    .fixed-header {
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        background-color: white;
        padding: 15px 10px;
        z-index: 999;
        border-bottom: 1px solid #ddd;
    }
    .content {
        margin-top: 120px;
    }
    </style>
    <div class="fixed-header">
        <h1 style="margin-left:300px;">RAG Bot (Langchain + ChromaDB + Gemini)</h1>
    </div>
    """,
    unsafe_allow_html=True
)

client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = client.get_or_create_collection(COLLECTION_NAME)
embedder = HuggingFaceEmbeddings(model_name=EMBEDDER_MODEL)
vectorstore = Chroma(client=client, collection_name=COLLECTION_NAME, embedding_function=embedder)
retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})


def rag_answer(question: str, top_k=TOP_K):
    context = retrieve_context_from_chroma(retriever, embedder, collection, question, top_k=top_k)
    if not context:
        return "No relevant documents found.", []
        
    context_text = "\n\n".join(context)
    prompt = f"Use the following context to answer the question:\n\n{context_text}\n\nQuestion: {query}\nAnswer:"
    answer = generate_with_single_input(prompt)["content"]
    
    return answer, context


if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "processing" not in st.session_state:
    st.session_state.processing = False
if "current_query" not in st.session_state:
    st.session_state.current_query = ""
if "last_answer" not in st.session_state:
    st.session_state.last_answer = ""
if "last_sources" not in st.session_state:
    st.session_state.last_sources = []


with st.sidebar:
    st.title("⚙️ Controls")
    top_k = st.slider("Top-K Documents", 1, 10, TOP_K)
    if st.button("Clear Conversation"):
        st.session_state.chat_history = []

st.markdown('<div class="content">', unsafe_allow_html=True)

for turn in st.session_state.chat_history:
    with st.chat_message("user"):
        st.write(turn["query"])
    with st.chat_message("assistant"):
        st.markdown("**💡 Answer:**")
        st.write(turn["answer"])
        # if turn["sources"]:
        #     with st.expander("📖 Sources"):
        #         for doc, meta in turn["sources"]:
        #             st.markdown(f"- **Doc:** {meta.get('doc', 'unknown')} | **Page:** {meta.get('page', '')}")
        #             st.write(doc)

query = st.chat_input("💬 Ask a question")

if query:
    st.session_state.current_query = query
    st.session_state.processing = True

if st.session_state.processing:
    with st.spinner("🔍 Thinking..."):
        # answer, sources = rag_answer(st.session_state.current_query, top_k=top_k)
        answer, sources = rag_answer(st.session_state.current_query, top_k=top_k)
        st.session_state.last_answer = answer
        st.session_state.last_sources = sources
        st.session_state.chat_history.append({
            "query": st.session_state.current_query,
            "answer": answer,
            "sources": sources
        })
        st.session_state.processing = False

if st.session_state.last_answer:
    with st.chat_message("user"):
        st.write(st.session_state.current_query)
    with st.chat_message("assistant"):
        st.write(st.session_state.last_answer)
        # if st.session_state.last_sources:
        #     # with st.expander("📖 Sources"):
        #     #     for sources in st.session_state.last_sources:
        #     #         st.markdown(f"- **Doc:** {meta.get('doc', 'unknown')} | **Page:** {meta.get('page', '')}")
        #     #         st.write(doc)

st.markdown('</div>', unsafe_allow_html=True)
