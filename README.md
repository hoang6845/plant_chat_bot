# Plant RAG FastAPI + Ollama

Server này dùng embedding model đã train, FAISS index và Ollama local để hỏi đáp thực vật bằng tiếng Việt.

## Cấu trúc thư mục

```text
plant_rag_fastapi_ollama/
├── app/
├── plant_embedding_model/final/
├── plant_rag_index/
├── requirements.txt
├── .env.example
└── test_api.py
```

Bạn cần copy vào:

```text
plant_embedding_model/final/       # model đã train
plant_rag_index/plant_faiss.index  # FAISS index
plant_rag_index/plant_docs.parquet # metadata/text docs
plant_rag_index/index_config.json  # optional nhưng nên có
```

## Cài Python packages

```bash
python -m venv .venv
source .venv/bin/activate          # macOS/Linux
# .venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

## Cài Ollama và tải model

Linux:

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull llama3.2
```

Test Ollama:

```bash
curl http://localhost:11434/api/chat -d '{"model":"llama3.2","messages":[{"role":"user","content":"Xin chào"}],"stream":false}'
```

## Cấu hình

```bash
cp .env.example .env
```

Sửa `.env` nếu cần:

```env
MODEL_DIR=./plant_embedding_model/final
RAG_DIR=./plant_rag_index
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2
```

## Chạy server

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Mở:

```text
http://localhost:8000/docs
```

## Test

Retrieve, không gọi LLM:

```bash
curl -X POST http://localhost:8000/retrieve -H "Content-Type: application/json" -d '{"question":"Abeliophyllum distichum phân bố ở đâu?","top_k":6,"min_score":0.6}'
```

Ask, có gọi Ollama:

```bash
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" -d '{"question":"Abeliophyllum distichum phân bố ở đâu và tình trạng bảo tồn thế nào?","top_k":6,"min_score":0.6}'
```
