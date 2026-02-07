from langgraph.graph import add_messages
from typing import TypedDict, Optional, Annotated

class GraphState(TypedDict):
    current_message: str
    messages: Annotated[list, add_messages]
    retrieved_chunks: Optional[str]
    summary: Optional[str]
