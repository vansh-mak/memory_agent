import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from typing import List
from datetime import datetime, timezone
import uuid

class EpisodicMemory:
    def __init__(self, persist_directory: str = "./chroma_db"):
        self.client = chromadb.PersistentClient(path=persist_directory)
        
        self.embedding_fn = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
        
        self.collection = self.client.get_or_create_collection(
            name="episodic_memory",
            embedding_function=self.embedding_fn,
            metadata={"heuristic": "cosine"}
        )

    def store_episode(self, conversation: str, summary: str, user_id: str = "default"):
        timestamp = datetime.now(timezone.utc).isoformat()
        
        self.collection.add(
            documents=[summary],
            metadatas=[{
                "user_id": user_id,
                "timestamp": timestamp,
                "full_conversation": conversation,
                "type": "episode"
            }],
            ids=[str(uuid.uuid4())]
        )

    def retrieve(self, query: str, user_id: str = "default", top_k: int = 2) -> List[dict]:
        results = self.collection.query(
            query_texts=[query],
            n_results=top_k,
            where={"user_id": user_id}
        )
        if not results["documents"][0]:
            return []
        
        episodes = []
        for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
            episodes.append({
                "summary": doc,
                "timestamp": meta["timestamp"],
                "full_conversation": meta["full_conversation"]
            })
        return episodes

    def get_recent(self, user_id: str = "default", top_k: int = 3) -> List[dict]:
        results = self.collection.get(
            where={"user_id": user_id},
            include=["documents", "metadatas"]
        )
        if not results["documents"]:
            return []

        episodes = []
        for doc, meta in zip(results["documents"], results["metadatas"]):
            episodes.append({
                "summary": doc,
                "timestamp": meta["timestamp"],
                "full_conversation": meta["full_conversation"]
            })

        episodes.sort(key=lambda x: x["timestamp"], reverse=True)
        return episodes[:top_k]