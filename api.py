"""FastAPI server for RAG service."""
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi import Request
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel
from typing import Optional, Dict, Any, List
from src.query_engine import QueryEngine
import logging
import pathlib

# Global query engine instance
_engine = None


def get_engine():
    """Get or initialize the QueryEngine."""
    global _engine
    # Set default similarity threshold for API
    os.environ['REFUSAL_SIMILARITY_THRESHOLD'] = '0.5'
    if _engine is None:
        _engine = QueryEngine()
        # Auto-index from ./data on startup
        if os.path.exists('data') and os.listdir('data'):
            print("Initializing index from ./data ...")
            _engine.index_documents('data')
            print("Index ready.")
    return _engine


# Module-level debug logger (so handlers can use it)
log_dir = pathlib.Path("logs")
log_dir.mkdir(exist_ok=True)
debug_logger = logging.getLogger("rag_debug")
debug_logger.setLevel(logging.INFO)
dh = logging.FileHandler(log_dir / "debug_requests.log")
dh.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
if not debug_logger.handlers:
    debug_logger.addHandler(dh)


# Create FastAPI app
app = FastAPI(
    title="RAG Question Answering API",
    description="Answer questions from indexed local documents",
    version="1.0.0",
)


@app.on_event("startup")
async def startup_event():
    print("Starting RAG API...")
    get_engine()
    print("Index ready.")


# Exception handler to log malformed JSON bodies
from fastapi.responses import JSONResponse


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    # Log a short snippet of the raw body to help debugging malformed JSON
    try:
        raw = (await request.body()).decode('utf-8', errors='replace')
    except Exception:
        raw = '<could not read body>'
    snippet = raw[:200]
    debug_logger.info(f"Validation error for path={request.url.path} body_snippet={snippet}")
    return JSONResponse(status_code=422, content={
        "detail": "Request body could not be parsed as JSON. See logs/debug_requests.log for a snippet.",
        "body_snippet": snippet
    })


@app.post("/debug/echo")
async def debug_echo(request: Request):
    """Return the parsed JSON body back to the caller. Useful to validate client-side JSON formatting."""
    try:
        data = await request.json()
    except Exception as e:
        # If parsing failed, return a clear error and log snippet
        try:
            raw = (await request.body()).decode('utf-8', errors='replace')
        except Exception:
            raw = '<could not read body>'
        debug_logger.info(f"Echo parse failed: {str(e)} body_snippet={raw[:200]}")
        raise HTTPException(status_code=422, detail=f"JSON parse error: {str(e)}. Body snippet logged.")
    return {"parsed": data}
# Pydantic models
class QueryRequest(BaseModel):
    question: str
    k: int = 4
    use_mmr: bool = False


class UsageInfo(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class QueryResponse(BaseModel):
    answer: str
    citations: list
    retrieved: list
    latency_ms: int
    usage: Optional[UsageInfo] = None
    rationale: Optional[Dict[str, Any]] = None


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "ok"}


@app.post("/answer", response_model=QueryResponse)
async def answer_question(request: QueryRequest):
    """
    Answer a question using the RAG system.
    
    - **question**: The question to answer (string)
    - **k**: Number of top-k documents to retrieve (default 4)
    - **use_mmr**: Enable MMR (Maximal Marginal Relevance) reranking for diverse results (default false)
    
    Returns:
    - **answer**: The generated answer based on context
    - **citations**: List of source citations [file:chunk_id]
    - **retrieved**: List of retrieved chunks with metadata
    - **latency_ms**: Query latency in milliseconds
    - **usage**: Token usage info if available
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    
    try:
        engine = get_engine()
        result = engine.query(request.question, k=request.k, use_mmr=request.use_mmr)
        
        # Convert usage object to UsageInfo if possible
        usage_dict = None
        if result.get('usage'):
            usage_obj = result['usage']
            # support both dicts and objects with attributes
            if isinstance(usage_obj, dict):
                usage_dict = UsageInfo(
                    prompt_tokens=usage_obj.get('prompt_tokens', 0),
                    completion_tokens=usage_obj.get('completion_tokens', 0),
                    total_tokens=usage_obj.get('total_tokens', 0)
                )
            else:
                usage_dict = UsageInfo(
                    prompt_tokens=getattr(usage_obj, 'prompt_tokens', 0),
                    completion_tokens=getattr(usage_obj, 'completion_tokens', 0),
                    total_tokens=getattr(usage_obj, 'total_tokens', 0)
                )

        # Sanitize retrieved items to ensure JSON-serializable types (no numpy types)
        sanitized_retrieved = []
        for r in result.get('retrieved', []):
            try:
                sim = r.get('similarity')
                if sim is not None:
                    sim = float(sim)
            except Exception:
                sim = None
            try:
                dist = r.get('distance')
                if dist is not None:
                    dist = float(dist)
            except Exception:
                dist = None

            sanitized_retrieved.append({
                'id': r.get('id'),
                'text': r.get('text'),
                'source': r.get('source'),
                'distance': dist,
                'similarity': sim
            })

        return QueryResponse(
            answer=result.get('answer'),
            citations=result.get('citations', []),
            retrieved=sanitized_retrieved,
            latency_ms=result.get('latency_ms', 0),
            usage=usage_dict,
            rationale=result.get('rationale')
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")


@app.post("/index")
async def trigger_indexing(data_path: str = "data"):
    """
    Manually trigger document indexing.
    
    - **data_path**: Path to the data directory (default: ./data)
    """
    try:
        if not os.path.exists(data_path):
            raise HTTPException(status_code=400, detail=f"Path {data_path} does not exist")
        
        engine = get_engine()
        engine.index_documents(data_path)
        return {"status": "indexing_complete", "path": data_path}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error indexing: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
