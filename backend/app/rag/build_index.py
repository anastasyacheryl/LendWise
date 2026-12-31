"""Build the policy index. Run from the backend folder:  python -m app.rag.build_index"""
import logging
from collections import Counter

from .config import POLICY_DOCUMENTS, RagSettings
from .documents import load_chunks
from .gemini import GeminiClient
from .retriever import build_index


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    settings = RagSettings()
    chunks = load_chunks(settings.policy_dir, POLICY_DOCUMENTS, settings.chunk_chars, settings.overlap_chars)
    stored = build_index(chunks, settings, GeminiClient(settings))
    for document, count in Counter(c.document for c in chunks).items():
        print(f"{document}: {count} chunks")
    print(f"Stored {stored} chunks in {settings.index_dir} ({settings.embedding_model})")


if __name__ == "__main__":
    main()
