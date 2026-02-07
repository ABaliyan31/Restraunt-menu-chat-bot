from ..state import GraphState
from app.services.llm import call_llm
from langchain_core.messages import HumanMessage, AIMessage
MAX_MESSAGES = 5

def current_question_answer(state: GraphState) -> dict:
    messages = state["messages"]
    current_message = state["current_message"]
    summary = state.get("summary")

    prompt = f"""
        Previous summary:
        {summary or "None"}

        Current Question:
        {current_message}

        Answer the question using the previous chat summary if applicable, else just answer the question directly.
        """
    ai_answer = call_llm(
        system_prompt="",
        user_prompt=prompt,
    )

    ai_answer = AIMessage(content=ai_answer)
    human_question = HumanMessage(content=current_message)
    updated_messages = messages + [human_question, ai_answer]

    return {
        "messages": updated_messages[-MAX_MESSAGES:],
        "summary": summary,
    }