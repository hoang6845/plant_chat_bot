import json
import requests

BASE_URL = "http://localhost:8000"
question = "Abeliophyllum distichum phân bố ở đâu và tình trạng bảo tồn thế nào?"

for endpoint in ["retrieve", "ask"]:
    print(f"Testing /{endpoint} ...")
    r = requests.post(f"{BASE_URL}/{endpoint}", json={"question": question, "top_k": 6, "min_score": 0.6}, timeout=240)
    print(r.status_code)
    print(json.dumps(r.json(), ensure_ascii=False, indent=2)[:5000])
