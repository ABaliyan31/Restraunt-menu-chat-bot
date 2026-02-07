from typing import Dict
from ..state import GraphState
from app.services.llm import call_llm
from langchain_core.messages import HumanMessage, AIMessage

# -------------------------------
# Configuration
# -------------------------------

MAX_MESSAGES = 5

CONVERSATION_SUMMARY_SYSTEM_PROMPT = """
You are an expert conversation summarization engine used inside a
production-grade restaurant assistant system.

Your job is to summarize an ongoing user–assistant conversation in a way
that preserves ALL important user intent while removing redundancy.

### Objectives
- Preserve the user's **current goal**, preferences, and constraints
- Retain references to menu items, prices, cuisines, dietary needs
- Keep questions that are still unanswered
- Maintain conversational context needed for future turns
- Remove chit-chat, repetition, and filler

### Rules
- DO NOT invent information
- DO NOT answer questions
- DO NOT change meaning or tone
- DO NOT include assistant reasoning
- DO NOT include irrelevant pleasantries

### Style Guidelines
- Be concise but complete
- Use neutral, factual language
- Write in third person
- Prefer bullet points if multiple intents exist
- Use a single short paragraph if intent is simple

### Inputs you receive
1. Previous conversation summary (may be empty)
2. Recent conversation messages (latest turns)

### Output requirements
- Return ONLY the updated summary text
- The summary should be short enough to fit into future LLM context
- The summary must allow a downstream LLM to correctly answer future queries

You are a memory compression system. Accuracy and precision matter more
than creativity.
"""


def _summarize(
    messages: list,  # could be HumanMessage or AIMessage
    previous_summary: str | None,
) -> str:
    """
    Convert HumanMessage and AIMessage to labeled text for summarization.
    """

    messages_text = []
    for m in messages:
        if isinstance(m, HumanMessage):
            messages_text.append(f"Human: {m.content}")
        elif isinstance(m, AIMessage):
            messages_text.append(f"AI: {m.content}")
        else:
            messages_text.append(str(m))

    prompt = f"""
        Previous summary:
        {previous_summary or "None"}

        Conversation messages:
        {chr(10).join(messages_text)}

        Update the summary concisely while preserving intent.
        """

    return call_llm(
        system_prompt=CONVERSATION_SUMMARY_SYSTEM_PROMPT,
        user_prompt=prompt,
    )




def conversation_summary_node(state: GraphState) -> dict:
    messages = state["messages"]
    current_message = state["current_message"]
    summary = state.get("summary")

    if len(messages) <= MAX_MESSAGES:
        return {
            "current_message": current_message,
            "messages": messages,
            "summary": summary,  # preserve existing summary
        }

    # Generate new summary
    new_summary_text = _summarize(
        messages=messages,
        previous_summary=summary,
    )
    

    # Append the summary to messages
    updated_messages = messages

    # Keep only last MAX_MESSAGES for messages state
    return {
        "current_message": current_message,
        "messages": updated_messages[-MAX_MESSAGES:], 
        "summary": new_summary_text,
    }
