from typing import List
import os
from dotenv import load_dotenv
try:
    from openai import OpenAI
except Exception:
    OpenAI = None


class EmbeddingGenerator:
    def __init__(self, model: str = "text-embedding-3-small"):
        load_dotenv()
        self.model = model
        if OpenAI is None:
            raise RuntimeError("openai package not available")
        self.client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))

    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Batch-generate embeddings for a list of texts using OpenAI's embeddings API."""
        if not texts:
            return []
        # OpenAI python client supports batch input
        resp = self.client.embeddings.create(model=self.model, input=texts)
        # resp.data is a list aligning with texts
        embeddings = [item.embedding for item in resp.data]
        return embeddings