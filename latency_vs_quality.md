# Latency vs Quality — Quick Reference

This short note summarizes the key trade-offs between latency and answer quality in a Retrieval-Augmented Generation (RAG) system and recommended operating points.

## Core trade-off
- Higher-quality answers usually require more context, stronger models, and extra reranking — all of which increase latency and cost.
- Lower-latency systems favor smaller context, lighter models, local processing, and caching — which can reduce coverage and increase refusal/hallucination risk.

## Levers, effects, and guidance
- Increase k (top-k retrieved chunks)
  - Quality: ↑ (more facts available)
  - Latency: ↑ (additional retrieval work + longer prompts)
  - Cost: ↑ (LLM tokens may increase)
  - Guidance: Start at k=4 for balanced apps; raise to 6–8 for deep research queries.

- Add reranking (MMR vs cross-encoder)
  - MMR (light, on-client): small latency ↑, improves diversity
  - Cross-encoder (heavy): moderate latency ↑, improves precision@k
  - Guidance: enable MMR by default; use cross-encoder only when precision is critical.

- Use stronger LLMs (gpt-4 vs smaller models)
  - Quality: ↑ (better synthesis & citation handling)
  - Latency & Cost: ↑ significantly
  - Guidance: Use stronger LLM for high-stakes responses; use smaller/cheaper models for conversational assistants.

- Local vs remote embeddings
  - Remote (OpenAI): high quality, network latency, cost per embedding
  - Local (sentence-transformers): lower cost, faster for many queries, slightly different embedding quality
  - Guidance: Use OpenAI embeddings for best quality; switch to local for scale/cost or privacy requirements.

- Caching
  - Answers and embeddings caching dramatically cuts latency/cost for repeated queries.
  - Guidance: Always cache identical queries and embedding results when possible.

## Recommended operating points
- Fast / low-cost demo (developer):
  - Local embeddings (sentence-transformers), k=1–2, no cross-encoder, cache enabled
  - Expected latency: sub-second to ~1s
  - Use when interactivity matters more than exhaustive answers

- Balanced production (recommended):
  - OpenAI embeddings, k=4, fetch 2×k, MMR enabled, gpt-4 (or similar), caching for hot queries
  - Expected latency: ~1–3s per query
  - Good balance of correctness, coverage, and responsiveness

- High-coverage / high-quality (research or critical):
  - OpenAI embeddings, k≥8, cross-encoder reranker, gpt-4, optional human-in-the-loop verification
  - Expected latency: several seconds (or more with human review)
  - Use when correctness and completeness outweigh cost/latency

## Practical steps to pick a point
1. Define SLOs: p50/p95 latency and max cost/query. 
2. Run an evaluation set (10–100 QA pairs) and measure precision@k and hallucination rate across k and rerankers.
3. Choose the smallest k and lightest reranker that meet quality targets.
4. Add caching for hot queries and batch embedding calls for indexing to reduce cost.

## Monitoring signals to watch
- Latency (p50, p95, p99)
- Refusal rate ("I don't know...")
- Hallucination rate (from labeled evals)
- Cost per query (embedding vs LLM split)
- Retrieval precision@k and NDCG

## Quick heuristic
- Need fast interactive UX: prefer local embeddings + small k + caching.
- Need authoritative answers: prefer larger k + cross-encoder + stronger LLM; accept higher latency.

---

