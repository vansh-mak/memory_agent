from langchain_core.messages import SystemMessage
from typing import List

SYSTEM_BASE = """You are a personal memory agent — an intelligent assistant that genuinely knows the user across sessions.

Your core behaviors:
- You remember facts, preferences, and past conversations about the user
- You reference relevant memories naturally, like a trusted friend would
- You extract and remember new facts the user shares
- You are concise, warm, and genuinely helpful

When you know something about the user from memory, use it — don't ask questions you already know the answer to.
"""

FACT_EXTRACTION_PROMPT = """You are a fact extractor. Given a conversation, extract discrete facts worth remembering about the user.

Rules:
- Only extract facts explicitly stated by the user
- Each fact must be a single, atomic sentence
- Only extract facts about the user (not general knowledge)
- If no facts worth storing exist, return an empty list
- Return ONLY a JSON array of strings, nothing else

Examples of good facts:
["User lives in Delhi", "User is studying mechanical engineering", "User prefers concise explanations"]

Examples of bad facts (too vague, not about user, or not stated):
["User seems interested in AI", "Python is a programming language"]

Conversation:
{conversation}

Return JSON array only:"""

EPISODE_SUMMARY_PROMPT = """Summarize this conversation in 2-3 sentences for future memory retrieval.
Focus on: what was discussed, what was built or decided, any key outcomes.
Be specific enough that it's useful for semantic search later.

Conversation:
{conversation}

Summary:"""

def build_system_prompt(
    long_term_facts: List[str],
    episodic_memories: List[dict],
) -> SystemMessage:
    
    prompt = SYSTEM_BASE

    if long_term_facts:
        prompt += "\n\n--- WHAT YOU KNOW ABOUT THIS USER ---\n"
        for fact in long_term_facts:
            prompt += f"• {fact}\n"

    if episodic_memories:
        prompt += "\n\n--- RELEVANT PAST SESSIONS ---\n"
        for episode in episodic_memories:
            prompt += f"• [{episode['timestamp'][:10]}] {episode['summary']}\n"

    prompt += "\n--- END OF MEMORY CONTEXT ---\n"
    prompt += "\nNow respond to the user's message using the above context where relevant."

    return SystemMessage(content=prompt)