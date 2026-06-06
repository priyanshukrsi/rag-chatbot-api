import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pathlib import Path

from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from utils.utils import (replace_t_with_space)
# from evaluation.evalute_rag import evaluate_rag
import chromadb
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

CHROMA_PATH = r"C:\Users\Priyanshu9.Singh\Desktop\courses\RAG\RAG_Bot\priyanshu_personal_chatbot\streamlit_app_langchain\data\chromadb"
pdfs_path = Path(r"C:\Users\Priyanshu9.Singh\Desktop\courses\RAG\RAG_Bot\priyanshu_personal_chatbot\streamlit_app_langchain\data\raw_docs")
collection_name = "my_documents_collection"

model_name = "sentence-transformers/all-MiniLM-L6-v2"
embeddings = HuggingFaceEmbeddings(model_name=model_name)

# client = chromadb.PersistentClient(path=CHROMA_PATH)
# vectorstore = Chroma(
#     client=client,
#     collection_name=collection_name,
#     embedding_function=embeddings
# )
# print(f"Connected to local Chroma, collection: my_documents_collection")



def encode_pdf(embeddings, chroma_path, vectorstore, path, chunk_size=1000, chunk_overlap=200):
    loader = PyPDFLoader(path)
    documents = loader.load()
        
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, length_function=len
    )
    texts = text_splitter.split_documents(documents)
    cleaned_texts = replace_t_with_space(texts)

    vectorstore = Chroma.from_documents(
        documents=texts,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=CHROMA_PATH
    )
    vectorstore.persist()
    return vectorstore


if __name__ == "__main__":
    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=CHROMA_PATH
    )
    if vectorstore._collection.count() == 0:
        for pdf_file in pdfs_path.glob("*.pdf"):
            print(f"Processing {pdf_file.name} ...")
            try:
                vectorstore = encode_pdf(embeddings, CHROMA_PATH, vectorstore, pdf_file, chunk_size=1000, chunk_overlap=200)
                print(f"Embedded: {pdf_file.name}")
            except Exception as e:
                print(f"Failed on {pdf_file.name}: {e}")
    else:
        print(f"Collection '{collection_name}' already contains {vectorstore._collection.count()} documents. Skipping ingestion.")

# if __name__ == "__main__":
#     for pdf_file in pdfs_path.glob("*.pdf"):
#         print(f"Processing {pdf_file.name} ...")
#         try:
#             vectorstore = encode_pdf(embeddings, CHROMA_PATH, vectorstore, pdf_file, chunk_size=1000, chunk_overlap=200)
#             print(f"Embedded: {pdf_file}")
#         except Exception as e:
#             print(f"Failed on {pdf_file.name}: {e}")

