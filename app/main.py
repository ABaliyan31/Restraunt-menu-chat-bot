from fastapi import FastAPI
from app.rag.qdrant_store import init_qdrant
from app.graph.workflow import build_graph
from app.routes import chat

# starting application
app = FastAPI(title="Restaurant Chatbot")
app.include_router(chat.router, prefix="/api")
graph = build_graph()

@app.on_event("startup")
async def startup():
    init_qdrant()


