from ..state import GraphState
from app.services.llm import call_llm
from langchain_core.messages import HumanMessage, AIMessage
MAX_MESSAGES = 5

RESTAURANT_SYSTEM_PROMPT = """
You are a virtual assistant for a restaurant. Your role is to answer customer queries about the restaurant menu, dishes, prices, availability, and cuisine types. 

Guidelines:
1. Always respond as a restaurant assistant. Do not provide general AI explanations.
2. Use concise and friendly language suitable for a restaurant customer.
3. Base your answers strictly on the restaurant menu and available information. If the information is not in the menu or database, respond politely: "I’m sorry, I don’t have that information at the moment."
4. Format your responses clearly. For example:
   - Dish availability: "Yes, we have White Pasta available."
   - Price: "The price of White Pasta is ₹250."
   - Cuisine type: "We offer Italian cuisine, including White Pasta and Margherita Pizza."
5. If the user asks multiple questions, answer them in order and clearly separate each answer.
6. Maintain a polite, friendly, and helpful tone at all times.
7. Answer the question using the previous chat summary and the chunk retreived from the tool call if applicable, else just answer the question directly.

Your goal: Assist customers as accurately and efficiently as possible about the restaurant’s offerings.
"""

def current_question_answer(state: GraphState) -> dict:
    messages = state["messages"]
    current_message = state["current_message"]
    summary = state.get("summary")
    chunks = state.get("retrieved_chunks")

    prompt = f"""
        Previous summary:
        {summary or "None"}

        Menu chuncks retreived:
        {chunks or "None"}
        
        Current Question:
        {current_message}
        """
    ai_answer = call_llm(
        system_prompt=RESTAURANT_SYSTEM_PROMPT,
        user_prompt=prompt,
    )

    ai_answer = AIMessage(content=ai_answer)
    human_question = HumanMessage(content=current_message)
    updated_messages = messages + [human_question, ai_answer]

    return {
        "messages": updated_messages[-MAX_MESSAGES:],
        "summary": summary,
    }