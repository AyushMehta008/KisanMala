from fastapi import APIRouter
from pydantic import BaseModel
from utils.chatbot_utils import ask_chatbot

router = APIRouter()

class Query(BaseModel):
    question: str

@router.post("/ask")
def chatbot_query(q: Query):
    answer = ask_chatbot(q.question)
    return {"answer": answer}
