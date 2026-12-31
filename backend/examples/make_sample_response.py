"""Send examples/sample_request.json to /predict and save the response (evidence for the report).

Run from the backend folder:  python -m examples.make_sample_response
"""
import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app

EXAMPLES = Path(__file__).resolve().parent

with TestClient(app) as client:
    request = json.loads((EXAMPLES / "sample_request.json").read_text())
    response = client.post("/predict", json=request)
    response.raise_for_status()

(EXAMPLES / "sample_response.json").write_text(json.dumps(response.json(), indent=2))
print(json.dumps(response.json(), indent=2))
print("\nSaved examples/sample_response.json")
