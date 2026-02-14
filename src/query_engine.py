import time
import json
import os
from typing import List, Dict, Any
import numpy as np
from .data_processor import DataProcessor
from .embeddings import EmbeddingGenerator
from .vector_store import VectorStore
from .llm_interface import LLMInterface


class QueryEngine:
    def __init__(self, collection_name: str = "custom_llm"):
        self.data_processor = DataProcessor()
        self.embedding_generator = EmbeddingGenerator()
        self.vector_store = VectorStore(collection_name=collection_name)
        self.llm_interface = LLMInterface()
        self._indexed = False

    def index_documents(self, data_path: str):
        """Process and index documents located at data_path."""
        chunks = self.data_processor.process_documents(data_path)
        if not chunks:
            print("No chunks to index")
            return

        texts = [c['text'] for c in chunks]
        embeddings = self.embedding_generator.generate_embeddings(texts)

        # map chunks to expected format (id, text, source)
        docs = [{'id': c['id'], 'text': c['text'], 'source': c['source']} for c in chunks]
        self.vector_store.add_documents(docs, embeddings)
        self._indexed = True

    def query(self, question: str, k: int = 4, use_mmr: bool = False) -> Dict[str, Any]:
        """Run retrieval and generation for a question. Returns structured response.

        Args:
            question: User question
            k: Number of top-k results to retrieve
            use_mmr: If True, apply Maximal Marginal Relevance reranking for diversity
            
        Response keys: answer, citations (list), retrieved (list of dicts), latency_ms, usage
        """
        if not self._indexed:
            # try to index automatically from default folder
            print("Index not yet built, indexing from ./data ...")
            self.index_documents('data')

        t0 = time.time()
        q_emb = self.embedding_generator.generate_embeddings([question])[0]
        results = self.vector_store.query(q_emb, n_results=k, use_mmr=use_mmr)

        # Similarity-based refusal pre-check
        try:
            threshold = float(os.environ.get('REFUSAL_SIMILARITY_THRESHOLD', 0.65))
        except Exception:
            threshold = 0.65

        top_similarity = None
        per_candidate_similarities = []
        # Get embeddings safely. Avoid boolean checks on numpy arrays which raise
        # "The truth value of an array with more than one element is ambiguous".
        embeddings = results.get('embeddings')
        if embeddings is None:
            embeddings = []
        else:
            # If a numpy array was returned, convert to a Python list
            try:
                if isinstance(embeddings, np.ndarray):
                    embeddings = embeddings.tolist()
            except Exception:
                # if isinstance check fails for some reason, leave embeddings as-is
                pass

        if isinstance(embeddings, (list, tuple)) and len(embeddings) > 0:
            try:
                qv = np.array(q_emb)
                cand_embs = np.array(embeddings)
                sims = np.dot(cand_embs, qv) / (np.linalg.norm(cand_embs, axis=1) * (np.linalg.norm(qv) + 1e-8) + 1e-12)
                sims = np.nan_to_num(sims)
                top_similarity = float(np.max(sims))
                per_candidate_similarities = [float(s) for s in sims]
            except Exception:
                top_similarity = None
                per_candidate_similarities = []

        # If similarity is present and below threshold, refuse without calling LLM
        if top_similarity is not None and top_similarity < threshold:
            # Build retrieved list for logging/inspection and include per-candidate similarity
            retrieved = []
            ids = results.get('ids', [])
            docs = results.get('documents', [])
            metas = results.get('metadatas', [])
            dists = results.get('distances', [])
            for idx, _ in enumerate(ids):
                sim_val = per_candidate_similarities[idx] if idx < len(per_candidate_similarities) else None
                src = metas[idx].get('source', '') if idx < len(metas) else ''
                # normalize source filename for cleaner citations
                try:
                    src = os.path.basename(src)
                except Exception:
                    pass
                retrieved.append({
                    'id': ids[idx],
                    'text': docs[idx] if idx < len(docs) else '',
                    'source': src,
                    'distance': dists[idx] if idx < len(dists) else None,
                    'similarity': sim_val
                })

            latency_ms = int((time.time() - t0) * 1000)

            # Log the refusal event (best-effort)
            try:
                os.makedirs('logs', exist_ok=True)
                with open('logs/requests.log', 'a', encoding='utf-8') as fh:
                    log_entry = {
                        'timestamp': int(time.time()),
                        'question': question,
                        'k': k,
                        'retrieved_ids': [r['id'] for r in retrieved],
                        'latency_ms': latency_ms,
                        'refused': True,
                        'rationale': {'top_similarity': top_similarity, 'threshold': threshold}
                    }
                    fh.write(json.dumps(log_entry) + "\n")
            except Exception:
                pass

            return {
                'answer': "I don't know based on the indexed documents.",
                'citations': [],
                'retrieved': retrieved,
                'latency_ms': latency_ms,
                'usage': None,
                'rationale': {'top_similarity': top_similarity, 'threshold': threshold}
            }

        retrieved = []
        docs = results.get('documents', [])
        metas = results.get('metadatas', [])
        dists = results.get('distances', [])
        ids = results.get('ids', [])
        for idx, doc_text in enumerate(docs):
            sim_val = per_candidate_similarities[idx] if idx < len(per_candidate_similarities) else None
            src = metas[idx].get('source','') if idx < len(metas) else ''
            try:
                src = os.path.basename(src)
            except Exception:
                pass
            retrieved.append({'id': ids[idx], 'text': doc_text, 'source': src, 'distance': dists[idx] if idx < len(dists) else None, 'similarity': sim_val})

        # Prepare retrieval list for LLM in the expected dict form (no similarity field sent to LLM)
        llm_retrieval = [{'id': r['id'], 'text': r['text'], 'source': r['source']} for r in retrieved]

        llm_out = self.llm_interface.generate_response(question, llm_retrieval)

        latency_ms = int((time.time() - t0) * 1000)

        # Log the request
        try:
            os.makedirs('logs', exist_ok=True)
            with open('logs/requests.log', 'a', encoding='utf-8') as fh:
                log_entry = {
                    'timestamp': int(time.time()),
                    'question': question,
                    'k': k,
                    'retrieved_ids': [r['id'] for r in retrieved],
                    'latency_ms': latency_ms,
                    'usage': llm_out.get('usage')
                }
                fh.write(json.dumps(log_entry) + "\n")
        except Exception:
            pass

        # Build citations list from retrieved items that were used (source:file, id)
        citations = [f"{r['source']}:{r['id']}" for r in retrieved]

        response = {
            'answer': llm_out.get('answer'),
            'citations': citations,
            'retrieved': retrieved,
            'latency_ms': latency_ms,
            'usage': llm_out.get('usage')
        }

        # Attach rationale for transparency (if available)
        if top_similarity is not None:
            try:
                response['rationale'] = {'top_similarity': top_similarity, 'threshold': threshold}
            except Exception:
                pass

        return response