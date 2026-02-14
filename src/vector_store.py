import os
from typing import List, Dict, Any
import chromadb
import numpy as np


class VectorStore:
    def __init__(self, collection_name: str = "custom_llm"):
        persist_dir = os.path.join(os.getcwd(), "chroma_db")
        # Use new ChromaDB client API (persisted locally via PersistentClient)
        self.client = chromadb.PersistentClient(path=persist_dir)
        # create or get collection
        try:
            self.collection = self.client.get_collection(name=collection_name)
        except Exception:
            self.collection = self.client.create_collection(name=collection_name)

    def add_documents(self, docs: List[Dict[str, Any]], embeddings: List[List[float]]):
        """Add documents and embeddings.

        docs: list of dicts with keys 'id', 'text', 'source'
        embeddings: list of embedding vectors aligned to docs
        """
        ids = [d['id'] for d in docs]
        documents = [d['text'] for d in docs]
        metadatas = [{'source': d['source']} for d in docs]
        # upsert to collection
        self.collection.add(ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings)

    def _mmr_rerank(self, query_embedding: List[float], candidate_ids: List[str], 
                    candidate_embeddings: List[List[float]], k: int, 
                    lambda_param: float = 0.5) -> List[str]:
        """Maximal Marginal Relevance (MMR) reranking.
        
        Selects k documents that balance relevance (similarity to query) and diversity
        (dissimilarity to already-selected documents).
        
        lambda_param: balance between relevance (1.0) and diversity (0.0). Default 0.5.
        """
        if not candidate_ids:
            return []
        
        query_emb = np.array(query_embedding)
        candidate_embs = np.array(candidate_embeddings)
        
        # Compute similarities to query
        similarities = np.dot(candidate_embs, query_emb) / (np.linalg.norm(candidate_embs, axis=1) * np.linalg.norm(query_emb) + 1e-8)
        
        selected = []
        remaining_indices = list(range(len(candidate_ids)))
        
        # Greedy MMR selection
        while len(selected) < min(k, len(candidate_ids)):
            best_idx = None
            best_score = -float('inf')
            
            for i, idx in enumerate(remaining_indices):
                relevance = similarities[idx]
                
                # Diversity: minimum distance to already selected docs
                if selected:
                    selected_embs = candidate_embs[selected]
                    distances_to_selected = np.dot(selected_embs, candidate_embs[idx]) / (
                        np.linalg.norm(selected_embs, axis=1) * np.linalg.norm(candidate_embs[idx]) + 1e-8
                    )
                    diversity = 1 - np.max(distances_to_selected)
                else:
                    diversity = 1.0
                
                # MMR score
                mmr_score = lambda_param * relevance + (1 - lambda_param) * diversity
                
                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = i
            
            if best_idx is not None:
                selected.append(remaining_indices.pop(best_idx))
        
        return [candidate_ids[i] for i in selected]

    def query(self, query_embedding: List[float], n_results: int = 5, use_mmr: bool = False, 
              lambda_param: float = 0.5) -> Dict[str, Any]:
        """Query the vector store returning documents, metadatas, ids, distances.
        
        Args:
            query_embedding: Query vector
            n_results: Number of results to return
            use_mmr: If True, apply MMR reranking for diversity
            lambda_param: Balance between relevance (1.0) and diversity (0.0) in MMR. Default 0.5.
        """
        # Fetch more candidates if using MMR (to rerank from a larger pool)
        fetch_k = n_results * 2 if use_mmr else n_results
        
        results = self.collection.query(
            query_embeddings=[query_embedding], 
            n_results=min(fetch_k, 100),  # ChromaDB max is usually 100
            include=['metadatas', 'documents', 'distances', 'embeddings']
        )
        
        # Extract results
        ids = results.get('ids', [[]])[0]
        documents = results.get('documents', [[]])[0]
        metadatas = results.get('metadatas', [[]])[0]
        distances = results.get('distances', [[]])[0]
        embeddings = results.get('embeddings', [[]])[0]
        
        # Apply MMR reranking if requested
        if use_mmr and len(ids) > 0:
            mmr_ids = self._mmr_rerank(query_embedding, ids, embeddings, n_results, lambda_param)
            # Reorder results according to MMR selection
            mmr_indices = [ids.index(mid) for mid in mmr_ids]
            ids = [ids[i] for i in mmr_indices]
            documents = [documents[i] for i in mmr_indices]
            metadatas = [metadatas[i] for i in mmr_indices]
            distances = [distances[i] for i in mmr_indices]
        else:
            # Trim to n_results if not using MMR
            ids = ids[:n_results]
            documents = documents[:n_results]
            metadatas = metadatas[:n_results]
            distances = distances[:n_results]
        
        out = {
            'ids': ids,
            'documents': documents,
            'metadatas': metadatas,
            'distances': distances
        }
        # include embeddings for downstream similarity checks
        out['embeddings'] = embeddings
        return out