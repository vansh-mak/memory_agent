from pydantic import BaseModel

class ChatRequest(BaseModel):
    message: str
    user_id: str = "default"

class ChatResponse(BaseModel):
    response: str
    user_id: str
    facts_extracted: list[str] = []