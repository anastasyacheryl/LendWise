"""RAG settings. GEMINI_API_KEY comes from the environment or .env (loaded in app.config)."""
import os
from dataclasses import dataclass, field
from pathlib import Path

from ..config import BACKEND_DIR, PROJECT_ROOT

# File name -> title used in citations. Only the files listed here are indexed.
POLICY_DOCUMENTS = {
    "bnm_personal_financing_2025.pdf": "BNM Personal Financing (2025)",
    "bnm_fair_treatment_2024.pdf": "BNM Fair Treatment of Financial Consumers (2024)",
    "bnm_product_transparency_2024.pdf": "BNM Product Transparency and Disclosure (2024)",
}


@dataclass(frozen=True)
class RagSettings:
    policy_dir: Path = field(default_factory=lambda: Path(os.getenv("POLICY_DIR", PROJECT_ROOT / "docs" / "policies")))
    index_dir: Path = field(default_factory=lambda: Path(os.getenv("RAG_INDEX_DIR", BACKEND_DIR / "storage" / "chroma")))
    collection: str = "bnm_policies"

    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", "").strip(), repr=False)
    embedding_model: str = field(default_factory=lambda: os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2"))
    embedding_dim: int = 768
    # The free tier allows only 20 requests per day for gemini-3.8-flash, too few for this app.
    answer_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"))
    request_timeout_ms: int = 60_000

    # About 4 characters per token in English: 2,000 characters is roughly 500 tokens.
    chunk_chars: int = 2_000
    overlap_chars: int = 300

    top_k: int = 5
    # Also return the effective date section of every document that was found, so an answer can say when a rule starts.
    include_effective_dates: bool = True
    # Below this cosine similarity the best match counts as "not covered" and the LLM is not called.
    # Set on 14 development questions: off-topic ones scored at most 0.58, covered ones at least 0.73.
    min_similarity: float = field(default_factory=lambda: float(os.getenv("RAG_MIN_SIMILARITY", "0.62")))
