import uuid

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

import db
from agent import chat, reset_session

app = FastAPI(title="Memory Agent")


@app.on_event("startup")
def startup() -> None:
    db.init_db()


class ChatRequest(BaseModel):
    user_id: str
    message: str
    session_id: str | None = None


class ChatResponse(BaseModel):
    response: str
    session_id: str


class ResetRequest(BaseModel):
    session_id: str


@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(req: ChatRequest) -> ChatResponse:
    if not req.user_id or not req.message:
        raise HTTPException(status_code=400, detail="user_id and message are required")

    session_id = req.session_id or f"{req.user_id}-{uuid.uuid4().hex[:8]}"
    try:
        response_text = await chat(req.user_id, req.message, session_id)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Unexpected error: {exc}")

    return ChatResponse(response=response_text, session_id=session_id)


@app.post("/chat/reset")
async def chat_reset(req: ResetRequest) -> dict:
    reset_session(req.session_id)
    return {"status": "ok"}


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}
