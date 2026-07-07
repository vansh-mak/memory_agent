from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.schemas import ChatRequest, ChatResponse
from app.dependencies import long_term_memory, episodic_memory, get_or_create_session
from app.agent.graph import memory_agent, create_initial_state
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    return {"message": "Memory Agent is running"}

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    short_term = get_or_create_session(request.user_id)

    initial_state = create_initial_state(
        user_message=request.message,
        user_id=request.user_id,
        short_term=short_term,
        long_term=long_term_memory,
        episodic=episodic_memory,
    )

    final_state = await memory_agent.ainvoke(initial_state)

    return ChatResponse(
        response=final_state["ai_response"],
        user_id=request.user_id,
        facts_extracted=final_state["extracted_facts"],
    )

@app.get("/memory/{user_id}")
async def get_memory(user_id: str):
    facts = long_term_memory.get_all(user_id=user_id)
    episodes = episodic_memory.get_recent(user_id=user_id, top_k=5)
    return {
        "user_id": user_id,
        "facts": facts,
        "recent_episodes": [e["summary"] for e in episodes]
    }