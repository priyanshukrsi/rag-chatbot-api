import os
import json
import uuid
from pathlib import Path
from sentence_transformers import SentenceTransformer
import chromadb

JSON_FOLDER = r"C:\Users\Priyanshu9.Singh\Desktop\courses\RAG\RAG_Bot\priyanshu_personal_chatbot\streamlit_app\data\json_data_extracted"
COLLECTION_NAME = "org_docs"
BASE_CHUNK_SIZE = 100
CHUNK_OVERLAP = 20
CHROMA_PATH = r"C:\Users\Priyanshu9.Singh\Desktop\courses\RAG\RAG_Bot\priyanshu_personal_chatbot\streamlit_app\data\chromadb"
INGESTION_BATCH_SIZE = 50

client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = client.get_or_create_collection(COLLECTION_NAME)
print(f"Connected to local Chroma, collection: {COLLECTION_NAME}")

def recursive_split_text(text: str, chunk_size: int, overlap: int):
    separators = ["\n\n", "\n", " ", ""]
    final_chunks = []

    def _split(text, separators, chunk_size, overlap):
        if not separators or len(text) <= chunk_size:
            return [text]

        separator = separators[0]
        remaining_separators = separators[1:]
        
        chunks = text.split(separator)
        result = []
        for chunk in chunks:
            if len(chunk) > chunk_size:
                result.extend(_split(chunk, remaining_separators, chunk_size, overlap))
            else:
                result.append(chunk)
        return result

    split_chunks = _split(text, separators, chunk_size, overlap)

    for i in range(0, len(split_chunks)):
        chunk_text = split_chunks[i]
        if i > 0:
            overlap_text = split_chunks[i-1][-overlap:]
            chunk_text = overlap_text + chunk_text
        final_chunks.append(chunk_text)
        
    return final_chunks

def extract_and_chunk(file_path: Path):
    with open(file_path, "r", encoding="utf-8") as f:
        doc_data = json.load(f)
    
    doc_chunks = []
    
    doc_name = doc_data.get("name", file_path.stem)
    doc_type = "general"
    if "cv" in doc_name.lower() or "resume" in doc_name.lower():
        doc_type = "resume"
    elif "certificate" in doc_name.lower():
        doc_type = "certificate"
    elif "paper" in doc_name.lower():
        doc_type = "publication"
    
    for item in doc_data.get("texts", []):
        text_content = item.get("text")
        if not text_content or not text_content.strip():
            continue
            
        chunks = recursive_split_text(text_content, BASE_CHUNK_SIZE, CHUNK_OVERLAP)
        
        for chunk in chunks:
            metadata = {
                "source": doc_name,
                "label": item.get("label"),
                "page": item["prov"][0]["page_no"] if item.get("prov") else None,
                "document_type": doc_type
            }
            doc_chunks.append({
                "id": str(uuid.uuid4()),
                "text": chunk,
                "metadata": metadata
            })
            
    return doc_chunks

all_chunks = []
for json_file in Path(JSON_FOLDER).glob("*.json"):
    file_chunks = extract_and_chunk(json_file)
    all_chunks.extend(file_chunks)

print(f"Extracted a total of {len(all_chunks)} chunks from all JSON files.")

embedder = SentenceTransformer("all-MiniLM-L6-v2")

for i in range(0, len(all_chunks), INGESTION_BATCH_SIZE):
    batch_chunks = all_chunks[i:i + INGESTION_BATCH_SIZE]
    
    batch_texts = [c["text"] for c in batch_chunks]
    batch_ids = [c["id"] for c in batch_chunks]
    batch_metadatas = [c["metadata"] for c in batch_chunks]
    
    print(f"Embedding batch {i // INGESTION_BATCH_SIZE + 1} of {len(all_chunks) // INGESTION_BATCH_SIZE + 1}...")
    batch_embeddings = embedder.encode(batch_texts, show_progress_bar=False)
    
    collection.add(
        ids=batch_ids,
        embeddings=batch_embeddings.tolist(),
        documents=batch_texts,
        metadatas=batch_metadatas,
    )
    print(f"Added batch of size {len(batch_chunks)} to ChromaDB.")

print(f"Stored all {len(all_chunks)} chunks into local Chroma collection: {COLLECTION_NAME}")