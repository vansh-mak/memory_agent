from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from typing import List

class ShortTermMemory:
    def __init__(self, max_messages: int = 10):
        self.messages: List[BaseMessage] = []
        self.max_messages = max_messages

    def add_user_message(self, content: str):
        self.messages.append(HumanMessage(content=content))
        self._trim()

    def add_ai_message(self, content: str):
        self.messages.append(AIMessage(content=content))
        self._trim()

    def get_messages(self) -> List[BaseMessage]:
        return self.messages

    def _trim(self):
        if len(self.messages) > self.max_messages:
            self.messages = self.messages[-self.max_messages:]

    def clear(self):
        self.messages = []

    def get_summary_text(self) -> str:
        lines = []
        for msg in self.messages:
            role = "User" if isinstance(msg, HumanMessage) else "Agent"
            lines.append(f"{role}: {msg.content}")
        return "\n".join(lines)