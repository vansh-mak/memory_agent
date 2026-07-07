import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from typing import List
import uuid

class LongTermMemory:
    def __init__(self, persist_directory: str = "./chroma_db"):
        self.client = chromadb.PersistentClient(path=persist_directory)
        
        self.embedding_fn = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
        
        self.collection = self.client.get_or_create_collection(
            name="long_term_facts",
            embedding_function=self.embedding_fn,
            metadata={"heuristic": "cosine"}
        )

    def store(self, fact: str, user_id: str = "default"):
        self.collection.add(
            documents=[fact],
            metadatas=[{"user_id": user_id, "type": "fact"}],
            ids=[str(uuid.uuid4())]
        )

    def retrieve(self, query: str, user_id: str = "default", top_k: int = 3) -> List[str]:
        results = self.collection.query(
            query_texts=[query],
            n_results=top_k,
            where={"user_id": user_id}
        )
        if not results["documents"][0]:
            return []
        return results["documents"][0]

    def get_all(self, user_id: str = "default") -> List[str]:
        results = self.collection.get(
            where={"user_id": user_id}
        )
        return results["documents"]