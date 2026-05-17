import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

HIT_COLUMNS = ["rank", "score", "species_name", "section", "chunk_text"]

def clean_text(x: Any) -> str:
    if pd.isna(x):
        return ""
    return re.sub(r"\s+", " ", str(x)).strip()

class PlantRAG:
    def __init__(self, model_dir: str, rag_dir: str, max_length: int = 256, batch_size: int = 32, use_e5_prefix: bool = True, normalize_embeddings: bool = True, device: Optional[str] = None):
        self.model_dir = Path(model_dir)
        self.rag_dir = Path(rag_dir)
        self.max_length = max_length
        self.batch_size = batch_size
        self.use_e5_prefix = use_e5_prefix
        self.normalize_embeddings = normalize_embeddings
        self.device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.index_path = self.rag_dir / "plant_faiss.index"
        self.docs_path = self.rag_dir / "plant_docs.parquet"
        self.config_path = self.rag_dir / "index_config.json"
        if not self.index_path.exists():
            raise FileNotFoundError(f"Missing FAISS index: {self.index_path}")
        if not self.docs_path.exists():
            raise FileNotFoundError(f"Missing docs parquet: {self.docs_path}")
        if not self.model_dir.exists():
            raise FileNotFoundError(f"Missing model dir: {self.model_dir}")

        self.index = faiss.read_index(str(self.index_path))
        self.docs = pd.read_parquet(self.docs_path)
        if self.index.ntotal != len(self.docs):
            raise ValueError(f"Index/docs mismatch: index.ntotal={self.index.ntotal}, len(docs)={len(self.docs)}")

        self.index_config: Dict[str, Any] = {}
        if self.config_path.exists():
            with open(self.config_path, "r", encoding="utf-8") as f:
                self.index_config = json.load(f)

        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
        self.encoder = AutoModel.from_pretrained(str(self.model_dir), local_files_only=True)
        self.encoder.to(self.device)
        self.encoder.eval()
        test_emb = self.encode_texts(["sanity check"], mode="query")
        if test_emb.shape[1] != self.index.d:
            raise ValueError(f"Embedding dim {test_emb.shape[1]} != FAISS dim {self.index.d}")

    def add_query_prefix(self, text: str) -> str:
        text = clean_text(text)
        if not self.use_e5_prefix:
            return text
        return text if text.lower().startswith("query:") else "query: " + text

    @staticmethod
    def mean_pooling(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        summed = torch.sum(last_hidden_state * mask, dim=1)
        counts = torch.clamp(mask.sum(dim=1), min=1e-9)
        return summed / counts

    @torch.no_grad()
    def encode_texts(self, texts: List[str], mode: str) -> np.ndarray:
        assert mode in {"query", "passage"}
        texts = [self.add_query_prefix(t) if mode == "query" else clean_text(t) for t in texts]
        all_embs = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]
            encoded = self.tokenizer(batch, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt")
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            outputs = self.encoder(**encoded)
            emb = self.mean_pooling(outputs.last_hidden_state, encoded["attention_mask"])
            if self.normalize_embeddings:
                emb = F.normalize(emb, p=2, dim=1)
            all_embs.append(emb.detach().cpu().numpy().astype("float32"))
        return np.vstack(all_embs)

    def retrieve(self, query: str, top_k: int = 6, min_score: Optional[float] = 0.60, fallback_without_threshold: bool = True) -> pd.DataFrame:
        q_emb = self.encode_texts([query], mode="query")
        scores, indices = self.index.search(q_emb, top_k)
        rows = []
        for rank, idx in enumerate(indices[0], start=1):
            if idx < 0:
                continue
            score = float(scores[0][rank - 1])
            if min_score is not None and score < min_score:
                continue
            row = self.docs.iloc[int(idx)].to_dict()
            rows.append({"rank": rank, "score": score, "species_name": row.get("species_name", ""), "section": row.get("section", ""), "chunk_text": row.get("chunk_text", "")})
        hits = pd.DataFrame(rows, columns=HIT_COLUMNS)
        if len(hits) == 0 and fallback_without_threshold and min_score is not None:
            return self.retrieve(query=query, top_k=top_k, min_score=None, fallback_without_threshold=False)
        return hits

    def build_context(self, query: str, top_k: int = 6, min_score: Optional[float] = 0.60, max_chars_per_chunk: int = 1200, max_context_chars: int = 6000) -> Tuple[str, pd.DataFrame]:
        hits = self.retrieve(query=query, top_k=top_k, min_score=min_score)
        blocks, total_chars = [], 0
        for _, h in hits.iterrows():
            text = clean_text(h["chunk_text"])[:max_chars_per_chunk]
            block = f"[{int(h['rank'])}] score={h['score']:.4f}\nSpecies: {h['species_name']}\nSection: {h['section']}\nContent: {text}"
            if total_chars + len(block) > max_context_chars:
                break
            blocks.append(block)
            total_chars += len(block)
        return "\n\n".join(blocks), hits

    def make_prompt(self, question: str, top_k: int = 6, min_score: Optional[float] = 0.60, max_chars_per_chunk: int = 1200, max_context_chars: int = 6000) -> Tuple[str, pd.DataFrame]:
        context, hits = self.build_context(question, top_k, min_score, max_chars_per_chunk, max_context_chars)
        if not context.strip():
            return f"Bạn là trợ lý thực vật học. Không tìm thấy context đủ liên quan. Hãy trả lời rằng chưa đủ dữ liệu để kết luận.\n\nCâu hỏi:\n{question}\n\nTrả lời:", hits
        prompt = f"""
Bạn là trợ lý thực vật học.

Nhiệm vụ:
- Trả lời câu hỏi bằng tiếng Việt.
- Chỉ dùng thông tin trong Context.
- Nếu Context không đủ thông tin, nói rõ là chưa đủ dữ liệu.
- Nếu có nhiều loài trong Context, ưu tiên loài/section khớp nhất với câu hỏi.
- Không bịa thêm thông tin ngoài Context.
- Trả lời ngắn gọn, có căn cứ từ context.

Context:
{context}

Câu hỏi:
{question}

Trả lời:
""".strip()
        return prompt, hits

    def health(self) -> Dict[str, Any]:
        return {"model_dir": str(self.model_dir), "rag_dir": str(self.rag_dir), "index_vectors": int(self.index.ntotal), "docs": int(len(self.docs)), "faiss_dim": int(self.index.d), "device": str(self.device), "index_config": self.index_config}
