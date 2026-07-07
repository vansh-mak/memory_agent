from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from app.memory.short_term import ShortTermMemory
from app.memory.long_term import LongTermMemory
from app.memory.episodic import EpisodicMemory
from app.agent.prompts import (
    build_system_prompt,
    FACT_EXTRACTION_PROMPT,
    EPISODE_SUMMARY_PROMPT
)
from dotenv import load_dotenv
import os
import json

load_dotenv()

llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.1-8b-instant",
    temperature=0.7,
)

extractor_llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.1-8b-instant",
    temperature=0.0,
)

async def retrieve_node(state: dict) -> dict:
    user_id = state["user_id"]
    user_message = state["user_message"]
    long_term = state["long_term_memory"]
    episodic = state["episodic_memory"]

    facts = long_term.retrieve(query=user_message, user_id=user_id, top_k=4)
    episodes = episodic.retrieve(query=user_message, user_id=user_id, top_k=2)

    return {
        **state,
        "retrieved_facts": facts,
        "retrieved_episodes": episodes,
    }

async def think_node(state: dict) -> dict:
    short_term = state["short_term_memory"]
    user_message = state["user_message"]
    retrieved_facts = state["retrieved_facts"]
    retrieved_episodes = state["retrieved_episodes"]

    system = build_system_prompt(
        long_term_facts=retrieved_facts,
        episodic_memories=retrieved_episodes,
    )

    messages = [system] + short_term.get_messages() + [HumanMessage(content=user_message)]

    response = await llm.ainvoke(messages)
    ai_response = response.content

    short_term.add_user_message(user_message)
    short_term.add_ai_message(ai_response)

    return {
        **state,
        "ai_response": ai_response,
    }

async def extract_node(state: dict) -> dict:
    short_term = state["short_term_memory"]
    conversation_text = short_term.get_summary_text()

    prompt = FACT_EXTRACTION_PROMPT.format(conversation=conversation_text)

    response = await extractor_llm.ainvoke(prompt)

    try:
        raw = response.content.strip()
        if "```" in raw:
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        facts = json.loads(raw.strip())
    except Exception:
        facts = []

    return {
        **state,
        "extracted_facts": facts,
    }

async def store_node(state: dict) -> dict:
    user_id = state["user_id"]
    long_term = state["long_term_memory"]
    episodic = state["episodic_memory"]
    short_term = state["short_term_memory"]
    extracted_facts = state["extracted_facts"]
    conversation_text = short_term.get_summary_text()

    for fact in extracted_facts:
        long_term.store(fact=fact, user_id=user_id)

    summary_prompt = EPISODE_SUMMARY_PROMPT.format(conversation=conversation_text)
    summary_response = await extractor_llm.ainvoke(summary_prompt)
    summary = summary_response.content.strip()

    episodic.store_episode(
        conversation=conversation_text,
        summary=summary,
        user_id=user_id
    )

    return {
        **state,
        "store_complete": True,
    }