import os
import time
from dotenv import load_dotenv
try:
    from openai import OpenAI
except Exception:
    OpenAI = None


class LLMInterface:
    def __init__(self, model: str = "gpt-4"):
        load_dotenv()
        if OpenAI is None:
            raise RuntimeError("openai package not available")
        self.client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
        self.model = model

    def generate_response(self, query: str, retrieved: list) -> dict:
        """Generate a grounded response using retrieved chunks.

        retrieved: list of dicts {'id','text','source'} or tuples
        Returns: dict with keys 'answer','usage','latency_ms'
        """
        # Build context with citations. Each retrieved item should have id and source
        context_sections = []
        for item in retrieved:
            # item may be dict or arrays from vector store
            if isinstance(item, dict):
                cid = item.get('id')
                src = item.get('source')
                txt = item.get('text')
            else:
                cid = item.get('id')
                src = item.get('source')
                txt = item.get('text')
            context_sections.append(f"[{src}:{cid}] {txt}")

        context = "\n\n".join(context_sections)

        system_prompt = (
            "You are an assistant that must answer questions using only the provided context. "
            "If the answer cannot be found in the context, respond exactly: 'I don't know based on the indexed documents.' "
            "Cite sources inline using the format [filename:chunk_id] for any facts or claims quoted from the context."
        )

        user_prompt = f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer succinctly and include citations."

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]

        start = time.time()
        resp = self.client.chat.completions.create(model=self.model, messages=messages, temperature=0.0)
        latency_ms = int((time.time() - start) * 1000)

        # parse response
        try:
            answer = resp.choices[0].message.content
        except Exception:
            answer = getattr(resp, 'text', '')

        usage = None
        try:
            usage = resp.usage
        except Exception:
            usage = None

        return {"answer": answer, "usage": usage, "latency_ms": latency_ms}