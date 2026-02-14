1. Ingest/Index Script
Where in code:
data_processor.py (document loading, chunking)
embeddings.py (embedding generation)
vector_store.py (embedding storage in ChromaDB)
How it works:
Loads documents (PDFs, text) from your data directory.
Splits documents into chunks (e.g., by paragraph or fixed window).
For each chunk, generates an embedding using the OpenAI embedding model 
Stores chunk text and embedding in ChromaDB for fast retrieval.
Embedding model used:
In embeddings.py, you use OpenAI’s text-embedding-3-small 


2. Retriever &  Reranker
Where in code:
vector_store.py (retrieval, similarity, MMR reranking)
query_engine.py (retrieval orchestration)
How it works:
When a question is asked, it is embedded using the same OpenAI embedding model.
The query embedding is compared to all stored chunk embeddings using cosine similarity.
The top-k most similar chunks are retrieved.
MMR (Maximal Marginal Relevance) reranker:
If use_mmr is enabled (see API/CLI/UI), the top-k results are reranked to maximize both relevance and diversity, reducing redundancy in the context sent to the LLM.
MMR is implemented in vector_store.py and can be toggled per request.
Similarity metric:
Cosine similarity is used to measure how close the query embedding is to each chunk embedding.
Score ranges from -1 (opposite) to 1 (identical); in practice, relevant matches are typically above 0.5.



3. Prompting & Refusal Guardrails
Where in code:
query_engine.py (refusal logic, prompt construction)
llm_interface.py (LLM call)
How it works:
After retrieval, the system checks if the top chunk’s similarity score is above the REFUSAL_SIMILARITY_THRESHOLD (default 0.5, set in api.py, demo.py, and Streamlit UI).
If the score is below threshold, the system refuses to answer and returns a rationale explaining the refusal (e.g., “No chunk exceeded similarity threshold 0.5”).
If above threshold, the system constructs a prompt for the LLM, including the user’s question and the retrieved context.
LLM model used:
In llm_interface.py, you use OpenAI’s gpt-3.5-turbo or gpt-4 (as specified in your code/config) to generate the answer.



4. API Endpoint & Response Schema
Where in code:
api.py (FastAPI server)
How it works:
/answer endpoint: Accepts a POST request with a question, runs retrieval and refusal logic, and returns a JSON response.
Response includes:
answer: The generated answer (or refusal message)
rationale: Explanation of why the answer was given or refused (includes similarity score and threshold)
retrieved: List of retrieved chunks with their similarity scores
citations: Source info for retrieved chunks
latency_ms: Time taken to process the request
Schema:
Defined in the Pydantic models in api.py.



5. Logging/Metrics & Config Handling
Where in code:
requests.log: Logs every query and response (see logging setup in api.py and query_engine.py)
debug_requests.log: Logs malformed or problematic requests.
Config handling:
Similarity threshold (REFUSAL_SIMILARITY_THRESHOLD) is set in api.py, demo.py, and as a slider in app.py (Streamlit).
Embedding and LLM model names are set in embeddings.py and llm_interface.py.



