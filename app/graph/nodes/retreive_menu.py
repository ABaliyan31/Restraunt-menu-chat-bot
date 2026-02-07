from ..state import GraphState
from app.rag.retriever import retrieve_relevant_chunks
from typing import Dict


def vector_retriever_node(state: GraphState) -> Dict:
    """
    LangGraph node: fetches relevant chunks from the vector DB.
    Expects `current_message` in state.
    """
    query = state.get("current_message")
    if not query:
        return state
    chunks = retrieve_relevant_chunks(query, k=5)

    state["retrieved_chunks"] = chunks

    return state