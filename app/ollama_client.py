import requests

class OllamaClient:
    def __init__(self, base_url: str = "http://localhost:11434", model: str = "llama3.2"):
        self.base_url = base_url.rstrip("/")
        self.model = model

    def chat(self, prompt: str, temperature: float = 0.2, num_ctx: int = 4096, timeout: int = 180) -> str:
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "Bạn là trợ lý thực vật học. Chỉ trả lời dựa trên context được cung cấp. Nếu context không đủ, nói rõ là chưa đủ dữ liệu."},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "options": {"temperature": temperature, "num_ctx": num_ctx},
        }
        resp = requests.post(url, json=payload, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        if "message" in data and "content" in data["message"]:
            return data["message"]["content"].strip()
        if "response" in data:
            return str(data["response"]).strip()
        return str(data)
