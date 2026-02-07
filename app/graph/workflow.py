from langgraph.graph import StateGraph
from .state import GraphState
from langgraph.checkpoint.memory import MemorySaver
from .nodes.conversation_summary import conversation_summary_node
from .nodes.current_question_answer import current_question_answer
checkpointer = MemorySaver()

def build_graph():
    builder = StateGraph(GraphState)

    builder.add_node(
        "conversation_summary",
        conversation_summary_node
    )
    builder.add_node(
        "current_answer",
        current_question_answer
    )

    builder.add_edge(
        "conversation_summary",  # from
        "current_answer"        # to
    )

    builder.set_entry_point("conversation_summary")
    builder.set_finish_point("current_answer")

    return builder.compile(checkpointer=checkpointer)

