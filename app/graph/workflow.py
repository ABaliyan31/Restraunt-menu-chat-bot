from langgraph.graph import StateGraph
from .state import GraphState
from app.services.llm import call_llm
from langgraph.checkpoint.memory import MemorySaver
from .nodes.conversation_summary import conversation_summary_node
from .nodes.current_question_answer import current_question_answer
from .nodes.retreive_menu import vector_retriever_node
checkpointer = MemorySaver()

TOOL_CHECK_SYSTEM_PROMPT = """
You are a meta-agent responsible for deciding whether a user query
requires fetching information from the restaurant menu vector database.

Only query the vector database if the user is asking about:
- Availability of specific dishes (e.g., "Do you have white pasta?", "Is paneer tikka available?")
- Prices of menu items (e.g., "How much is the Margherita pizza?", "Price of Italian pasta?")
- Categories or types of food offered (e.g., "Do you have Italian cuisine?", "Any vegan options?")
- Ingredients or dietary restrictions (e.g., "Does this pasta have cheese?", "Gluten-free dishes?")

Do NOT query the vector database if the questions are:
- General restaurant information (e.g., "What are your opening hours?", "Where is the restaurant located?")
- Chit-chat, greetings, or unrelated topics (e.g., "Hello!", "What's the weather today?")

Rules:
1. Respond ONLY with 'YES' if the query requires fetching information from the menu.
2. Respond ONLY with 'NO' if the query can be answered without using the vector database.
3. Do not include any extra text or explanations; output must be exactly 'YES' or 'NO'.

Examples:
- "Do you have white pasta?" → YES
- "How much is the Margherita pizza?" → YES
- "Do you serve vegan dishes?" → YES
- "What time do you open?" → NO
- "Hello, how are you?" → NO
"""


def _llm_needs_tool(user_query: str, previous_summary: str | None = None) -> bool:
    """
    Ask the LLM if it needs to fetch external information (vector DB)
    """
    prompt = f"""
        Previous summary:
        {previous_summary or "None"}

        User query:
        {user_query}

        Do you need to fetch information from the restaurant menu database to answer this query? Just Answer in YES or NO.
        """
    
    response = call_llm(
        system_prompt=TOOL_CHECK_SYSTEM_PROMPT,
        user_prompt=prompt,
    )
    answer = response.strip().upper()
    return answer == "YES"


def _needs_tool(state: dict) -> bool:
    query = state.get("current_message", "")
    previous_summary = state.get("summary")
    ans = _llm_needs_tool(query, previous_summary)
    return "tool" if ans else "no_tool"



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

    builder.add_node(
        "vector_retriever", 
        vector_retriever_node
    )

    
    builder.add_edge(
        "vector_retriever", 
        "current_answer"
    ) 


    builder.set_entry_point("conversation_summary")
    builder.set_finish_point("current_answer")


    builder.add_conditional_edges(
        "conversation_summary",  
        _needs_tool,                
        {
            "tool": "vector_retriever",
            "no_tool": "current_answer"
        }
    )


    return builder.compile(checkpointer=checkpointer)

