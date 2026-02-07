from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

from app.rag.loader import load_menu_documents
from app.rag.embeddings import embeddings

COLLECTION_NAME = "restaurant_menu"

_client: QdrantClient | None = None


def init_qdrant():
    global _client

    _client = QdrantClient(location=":memory:")

    docs = load_menu_documents()

    vectors = embeddings.embed_documents(
        [doc.page_content for doc in docs]
    )

    _client.recreate_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=len(vectors[0]),
            distance=Distance.COSINE
        )
    )

    points = [
        PointStruct(
            id=i,
            vector=vectors[i],
            payload={
                "text": docs[i].page_content,
                "metadata": docs[i].metadata,
            }
        )
        for i in range(len(vectors))
    ]

    _client.upsert(
        collection_name=COLLECTION_NAME,
        points=points
    )
    print("Qdrant client initialized successfully")

def get_qdrant_client() -> QdrantClient:
    if _client is None:
        raise RuntimeError("Qdrant client not initialized")
    return _client
