import os
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .ollama_client import OllamaClient
from .rag import HIT_COLUMNS, PlantRAG

load_dotenv()

def env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}

MODEL_DIR = os.environ.get("MODEL_DIR", "./plant_embedding_model/final")
RAG_DIR = os.environ.get("RAG_DIR", "./plant_rag_index")
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")
DEFAULT_TOP_K = int(os.environ.get("DEFAULT_TOP_K", "6"))
DEFAULT_MIN_SCORE = float(os.environ.get("DEFAULT_MIN_SCORE", "0.60"))
MAX_CONTEXT_CHARS = int(os.environ.get("MAX_CONTEXT_CHARS", "6000"))
MAX_CHARS_PER_CHUNK = int(os.environ.get("MAX_CHARS_PER_CHUNK", "1200"))
MAX_LENGTH = int(os.environ.get("MAX_LENGTH", "256"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "32"))
USE_E5_PREFIX = env_bool("USE_E5_PREFIX", True)

app = FastAPI(title="Plant Vietnamese RAG API", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
rag: Optional[PlantRAG] = None
ollama: Optional[OllamaClient] = None

class RetrieveRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(DEFAULT_TOP_K, ge=1, le=50)
    min_score: Optional[float] = Field(DEFAULT_MIN_SCORE, ge=-1.0, le=1.0)

class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(DEFAULT_TOP_K, ge=1, le=50)
    min_score: Optional[float] = Field(DEFAULT_MIN_SCORE, ge=-1.0, le=1.0)
    temperature: float = Field(0.2, ge=0.0, le=2.0)
    num_ctx: int = Field(4096, ge=1024, le=32768)

@app.on_event("startup")
def startup() -> None:
    global rag, ollama
    rag = PlantRAG(model_dir=MODEL_DIR, rag_dir=RAG_DIR, max_length=MAX_LENGTH, batch_size=BATCH_SIZE, use_e5_prefix=USE_E5_PREFIX)
    ollama = OllamaClient(base_url=OLLAMA_BASE_URL, model=OLLAMA_MODEL)

@app.get("/")
def root() -> Dict[str, Any]:
    return {"message": "Plant Vietnamese RAG API", "docs": "/docs", "endpoints": ["/health", "/retrieve", "/prompt", "/ask"]}

@app.get("/health")
def health() -> Dict[str, Any]:
    if rag is None:
        raise HTTPException(status_code=503, detail="RAG not loaded")
    return {"status": "ok", "ollama_base_url": OLLAMA_BASE_URL, "ollama_model": OLLAMA_MODEL, "rag": rag.health()}

@app.post("/retrieve")
def retrieve(req: RetrieveRequest) -> Dict[str, Any]:
    if rag is None:
        raise HTTPException(status_code=503, detail="RAG not loaded")
    hits_df = rag.retrieve(query=req.question, top_k=req.top_k, min_score=req.min_score)
    return {"question": req.question, "hits": hits_df[HIT_COLUMNS].to_dict(orient="records") if len(hits_df) else []}

@app.post("/prompt")
def prompt(req: RetrieveRequest) -> Dict[str, Any]:
    if rag is None:
        raise HTTPException(status_code=503, detail="RAG not loaded")
    prompt_text, hits_df = rag.make_prompt(req.question, req.top_k, req.min_score, MAX_CHARS_PER_CHUNK, MAX_CONTEXT_CHARS)
    return {"question": req.question, "prompt": prompt_text, "hits": hits_df[HIT_COLUMNS].to_dict(orient="records") if len(hits_df) else []}

@app.post("/ask")
def ask(req: AskRequest) -> Dict[str, Any]:
    if rag is None or ollama is None:
        raise HTTPException(status_code=503, detail="RAG/Ollama client not loaded")
    prompt_text, hits_df = rag.make_prompt(req.question, req.top_k, req.min_score, MAX_CHARS_PER_CHUNK, MAX_CONTEXT_CHARS)
    try:
        answer = ollama.chat(prompt=prompt_text, temperature=req.temperature, num_ctx=req.num_ctx)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Cannot call Ollama at {OLLAMA_BASE_URL}. Check Ollama is running and model `{OLLAMA_MODEL}` is pulled. Error: {e}")
    return {"question": req.question, "answer": answer, "hits": hits_df[HIT_COLUMNS].to_dict(orient="records") if len(hits_df) else [], "prompt": prompt_text, "ollama_model": OLLAMA_MODEL}
