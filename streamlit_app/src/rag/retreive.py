

def retrieve_from_chroma(embedder, collection, query: str, top_k):
    query_embedding = embedder.encode([query]).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=top_k)
    return results

