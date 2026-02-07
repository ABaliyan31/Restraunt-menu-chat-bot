from app.rag.embeddings import embeddings
from app.rag.qdrant_store import _client, COLLECTION_NAME, get_qdrant_client


def retrieve_relevant_chunks(query: str, k: int = 2):
    query_vector = embeddings.embed_query(query)
    client = get_qdrant_client()
    results = client.search(
        collection_name=COLLECTION_NAME,
        query_vector=query_vector,
        limit=k
    )

    return [
        hit.payload["text"]
        for hit in results
    ]
