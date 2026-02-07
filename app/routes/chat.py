from fastapi import APIRouter
router = APIRouter()


@router.post("/chat")
def chat(payload: dict):
    user_id = payload["user_id"]
    message = payload["message"]
    
    from app.main import graph
    result = graph.invoke(
        {
            "current_message": message,
            "messages": []
        },
        config={
            "configurable": {"thread_id": user_id}
        }
    )
    messages_str = [
        m.content if hasattr(m, "content") else str(m)
        for m in result.get("messages", [])
    ]

    return {
        "current_question": message,
        "messages": messages_str[-1]
    }
