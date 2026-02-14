# RAG System: Design Documentation

## Architecture & Data Flow

```
User Query
    ↓
[Embedding] → OpenAI text-embedding-3-small
    ↓
[Retrieval] → ChromaDB semantic search (top-k * 2)
    ↓
[Reranking] → MMR (Maximal Marginal Relevance)
    ↓
[Context] → Top-k diverse chunks + metadata
    ↓
[LLM] → gpt-4 with grounding prompt
    ↓
[Response] → Answer + citations [file:chunk_id] + usage/latency
    ↓
[Logging] → logs/requests.log (JSON: timestamp, q, k, latency, usage)
```

**Persistence:** ChromaDB stores index locally in `./chroma_db`. On-disk, survives restarts.

---

## Chunking / k / Threshold Choices (Why)

| Choice | Value | Why | Trade-off |
|--------|-------|-----|-----------|
| **Chunking** | Fixed 200 words, 50 overlap | Simple, deterministic, avoids langchain issues | May split semantic units awkwardly; sentence-aware chunking would be better but slower |
| **k (retrieval)** | 4 (default) | Balances context window (≈1000 tokens) with diversity | May miss context if doc set small; could increase to 8 for large corpus |
| **Fetch for MMR** | 2×k (8 candidates) | Gives MMR pool to select diverse k from | Slightly slower retrieval (but negligible for k≤10) |
| **MMR Lambda** | 0.5 | Balance: 50% relevance, 50% diversity | Could tune per domain (0.7 for precision, 0.3 for broad coverage) |
| **Hard threshold** | None (rely on LLM) | ChromaDB distances approximate; LLM judges relevance | Future: add confidence scoring + optional skip threshold |

---

## Prompt & Refusal Policy

**System Prompt:**
```
"You are an assistant that must answer questions using only the provided context. 
If the answer cannot be found in the context, respond exactly: 
'I don't know based on the indexed documents.'
Cite sources inline using the format [filename:chunk_id]."
```

**Refusal Trigger:** 
- If retrieved chunks don't match query semantically → LLM refuses
- If no chunks retrieved (e.g., out-of-scope query) → LLM refuses

**Why:**
- Minimizes hallucination risk
- Transparent to user: shows what was found vs. not found
- Grounded answers only

**Trade-off:** May refuse valid questions if chunking splits context or indexing incomplete.

---

## Trade-Offs Analysis

| Dimension | Choice | Pro | Con | Future |
|-----------|--------|-----|-----|--------|
| **Latency** | 1–4s/query | Real-time | Not sub-second (slower than cache) | Add Redis cache (60–70% speedup) |
| **Quality** | MMR + grounding | Diverse, grounded, low hallucination | Refusals on edge cases | Add confidence scoring + threshold |
| **Cost** | Pay-per-embedding + LLM | Precise billing | ~$0.01–0.05/query (scales with docs) | Local embeddings (50x cheaper) |
| **Privacy** | Local index + OpenAI API | Simple to deploy | Chunks sent to OpenAI (not on-prem) | Local embeddings + local LLM |
| **Scalability** | ChromaDB (single-machine) | Simple | Slow for 1M+ chunks | Weaviate/Pinecone at scale |




| **Latency (make it faster)** | Might reduce quality (smaller k, fewer chunks, less MMR), might increase cost if you use more compute to speed things, may reduce privacy if you rely on cached cloud responses | Faster answers could be less thorough or cost more in compute, privacy may be affected if using cloud shortcuts 
| **Quality (make answers more accurate/diverse)** | Slower (more chunks, MMR, grounding), higher cost (more LLM tokens), privacy could be compromised if you send more chunks to external LLM | Better answers take longer and cost more, may require sending more data externally
| **Cost (make it cheaper)**| Might reduce latency (smaller models, less retrieval), lower quality (cheaper embeddings or smaller LLM), privacy usually unaffected| Saving money can make answers slower or less accurate                                                           
| **Privacy (keep data local)**| Might increase latency (local LLM slower than cloud), increase cost (need GPUs), slightly reduce quality if local models are weaker | Keeping everything on-prem is safer but may be slower, cost more, and answer quality might drop                 


---

## If I Had 1 More Day, I Would…

**Priority order:**

### 1. Add Confidence Scoring & Retrieval Threshold
- Return confidence (min distance of top-k) to user
- Skip retrieval if confidence < threshold → proactive refusal
- Benefit: Better UX ("low confidence, use with caution")
- Implementation: Modify `VectorStore.query()` to return similarity scores; add threshold param to `QueryEngine.query()`

### 2. Implement Local Embeddings (sentence-transformers)
- Replace OpenAI with `all-MiniLM-L6-v2` or `all-mpnet-base-v2`
- Pros: No API calls, 10x faster, 50x cheaper, offline-capable
- Cons: Quality slightly lower than OpenAI
- Benefit: Cost + speed
- Implementation: Swap `EmbeddingGenerator` to use `sentence-transformers` library


### 3. Add Evaluation Suite
- Benchmark: precision@k, NDCG, hallucination rate
- Labeled QA pairs to measure quality
- Benefit: Data-driven iteration
- Implementation: Jupyter notebook with eval metrics; test on 50+ labeled QA pairs

### 4. Add Hybrid Search (BM25 + Semantic)
- Combine keyword search (exact term match) + semantic search
- Helps with rare terms, proper nouns, factual queries
- Benefit: Higher precision on specific queries
- Implementation: Add BM25 index (via `rank-bm25` lib); merge results with semantic search

### 5. Cache Responses & Embeddings
- Redis for repeated queries
- Embedding cache to avoid re-computing
- Benefit: 60–70% cost reduction
- Implementation: Add Redis caching layer in `QueryEngine.query()`



---

## Key Metrics to Track

| Category | Metric | Target |
|----------|--------|--------|
| **Retrieval** | Precision@4 | > 80% |
| | NDCG@4 | > 0.85 |
| | MRR | > 0.9 |
| **Generation** | Hallucination rate | < 5% |
| | Answer diversity | > 0.3 edit distance |
| **System** | Latency p50 | < 1.5s |
| | Latency p95 | < 3s |
| | Token usage/query | < 300 |
| | Cost/query | < $0.05 |
| | Refusal rate | Baseline (track) |

---

## Config & Deployment

- **.env**: `OPENAI_API_KEY` (required)
- **App modes:**
  - Streamlit: `streamlit run app.py`
  - FastAPI: `uvicorn api:app --reload`
  -$body = @{
  -question = "What is the main idea of the Transformer architecture?"
  -k = 4
  -use_mmr = $false
-}

# Call /answer and capture response
#$res = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/answer -Body      #($body | ConvertTo-Json -Depth 10) -ContentType 'application/json'

# Pretty-print the returned object as JSON so you can see nested fields
-$res | ConvertTo-Json -Depth 6
  - CLI: `python demo.py`
- **Logs**: `logs/requests.log` (JSON lines)
- **Index**: `./chroma_db/` (persisted, survives restart)

---

## Summary

This RAG system prioritizes **grounding, transparency, and observability**. Core design choices balance latency, quality, and cost. If given more time, the top priority is confidence scoring + local embeddings (cost + transparency), followed by hybrid search and evaluation dashboards for data-driven iteration.
