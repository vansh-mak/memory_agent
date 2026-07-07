from app.memory.short_term import ShortTermMemory
from app.memory.long_term import LongTermMemory
from app.memory.episodic import EpisodicMemory

long_term_memory = LongTermMemory(persist_directory="./chroma_db")
episodic_memory = EpisodicMemory(persist_directory="./chroma_db")

user_sessions: dict[str, ShortTermMemory] = {}

def get_or_create_session(user_id: str) -> ShortTermMemory:
    if user_id not in user_sessions:
        user_sessions[user_id] = ShortTermMemory(max_messages=10)
    return user_sessions[user_id]