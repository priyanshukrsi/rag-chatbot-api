from src.utils.utils import (retrieve_context_per_question,
                            show_context,
                            )

def retrieve_context_from_chroma(retriever, embedder, collection, query: str, top_k):
    context = retrieve_context_per_question(query, retriever)
    return context

