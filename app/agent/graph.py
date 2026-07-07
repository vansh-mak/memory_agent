from langgraph.graph import StateGraph, END
from app.agent.nodes import retrieve_node, think_node, extract_node, store_node
from app.memory.short_term import ShortTermMemory
from app.memory.long_term import LongTermMemory
from app.memory.episodic import EpisodicMemory
from typing import TypedDict, List, Any

class AgentState(TypedDict):
    user_id: str
    user_message: str
    short_term_memory: Any
    long_term_memory: Any
    episodic_memory: Any
    retrieved_facts: List[str]
    retrieved_episodes: List[dict]
    extracted_facts: List[str]
    ai_response: str
    store_complete: bool

def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("retrieve", retrieve_node)
    graph.add_node("think", think_node)
    graph.add_node("extract", extract_node)
    graph.add_node("store", store_node)

    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "think")
    graph.add_edge("think", "extract")
    graph.add_edge("extract", "store")
    graph.add_edge("store", END)

    return graph.compile()

def create_initial_state(
    user_message: str,
    user_id: str,
    short_term: ShortTermMemory,
    long_term: LongTermMemory,
    episodic: EpisodicMemory,
) -> AgentState:
    return AgentState(
        user_id=user_id,
        user_message=user_message,
        short_term_memory=short_term,
        long_term_memory=long_term,
        episodic_memory=episodic,
        retrieved_facts=[],
        retrieved_episodes=[],
        extracted_facts=[],
        ai_response="",
        store_complete=False,
    )

memory_agent = build_graph()