"""Tests for the policy RAG. Offline: Gemini is replaced by small fakes, the PDFs are the real ones."""
import hashlib
import re
from dataclasses import replace
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from google.genai import errors

from app.main import app, get_policy_assistant
from app.rag.answer import NOT_COVERED, DraftAnswer, DraftCitation, DraftClaim, PolicyAssistant
from app.rag.config import POLICY_DOCUMENTS, RagSettings
from app.rag.documents import Chunk, Line, chunk_lines, load_chunks
from app.rag.gemini import GeminiClient, GeminiError, GeminiRateLimitError
from app.rag.retriever import EFFECTIVE_DATE_SECTIONS, IndexNotReadyError, RetrievedChunk, Retriever, build_index

SETTINGS = RagSettings()
PERSONAL = "BNM Personal Financing (2025)"


@pytest.fixture(scope="module")
def chunks():
    return load_chunks(SETTINGS.policy_dir, POLICY_DOCUMENTS, SETTINGS.chunk_chars, SETTINGS.overlap_chars)


class FakeEmbedder:
    """Counts a few keywords, which is enough to make similar texts close.

    Small offsets from a hash of the text (-0.05 to 0.05) make every vector distinct. Many chunks contain
    none of the keywords, and Chroma's approximate search can miss matches when vectors are identical or
    tightly clustered, so the offsets go both ways to spread them out.
    """
    WORDS = ["tenure", "flat rate", "bnpl", "vulnerable", "advertisement", "complaint"]

    def _vector(self, text):
        keywords = [text.lower().count(word) + 0.01 for word in self.WORDS]
        digest = hashlib.sha256(text.encode("utf-8")).digest()[:8]
        return keywords + [(byte / 255 - 0.5) * 0.1 for byte in digest]

    def embed_documents(self, items):
        return [self._vector(text) for _, text in items]

    def embed_query(self, question):
        return self._vector(question)


class FakeRetriever:
    def __init__(self, hits):
        self.hits = hits

    def retrieve(self, question, k=None):
        return self.hits


class FakeLLM:
    def __init__(self, draft=None, error=None):
        self.draft, self.error, self.calls = draft, error, 0

    def generate(self, prompt, system, schema, model=None):
        self.calls += 1
        if self.error:
            raise self.error
        return self.draft


def _hit(similarity=0.8):
    chunk = Chunk(id="x#1", document=PERSONAL, section="10 General requirements", page_start=8, page_end=9,
                  printed_page_start=7, text="[page 8]\nS 10.1 The tenure shall not exceed 10 years.")
    return RetrievedChunk(chunk, similarity)


def _draft(excerpt=1, page=8, covered=True):
    claim = DraftClaim(text="The tenure must not exceed 10 years.", citations=[DraftCitation(excerpt=excerpt, page=page)])
    return DraftAnswer(parts=["maximum tenure"], limits=[], covered=covered, claims=[claim])


# ---- Extraction and chunking -----------------------------------------------------------------
def test_only_the_three_selected_documents_are_indexed(chunks):
    assert {c.document for c in chunks} == set(POLICY_DOCUMENTS.values())
    assert not any("credit_card" in name for name in POLICY_DOCUMENTS)


def test_known_paragraph_keeps_its_page_and_section(chunks):
    chunk = next(c for c in chunks if "S 10.1 The tenure of a personal financing product shall not exceed 10 years" in c.text)
    assert (chunk.document, chunk.page_start, chunk.printed_page_start) == (PERSONAL, 8, 7)
    assert chunk.section == "10 General requirements"


def test_headers_contents_and_unreadable_forms_are_removed(chunks):
    text = "\n".join(c.text for c in chunks)
    assert not re.search(r"^.{0,60}\d+ of \d+$", text, re.MULTILINE)
    assert "....." not in text
    assert "Kno Your" not in text


def test_chunks_are_bounded_and_mark_every_page(chunks):
    for chunk in chunks:
        assert len(chunk.text) <= SETTINGS.chunk_chars + 100
        marked = [int(p) for p in re.findall(r"^\[page (\d+)\]$", chunk.text, re.MULTILINE)]
        assert marked[0] == chunk.page_start and marked[-1] == chunk.page_end


def test_definitions_are_not_split(chunks):
    chunk = next(c for c in chunks if "“vulnerable consumer” refers to" in c.text)
    assert "(a) may face challenges" in chunk.text and "is not digitally savvy" in chunk.text.replace("\n", " ")


def test_chunks_overlap_within_a_section():
    lines = [Line(1, 1, "1 A", f"1.{i} " + "word " * 15) for i in range(1, 30)]
    result = chunk_lines("Doc", lines, chunk_chars=500, overlap_chars=100)
    assert len(result) > 2
    for first, second in zip(result, result[1:]):
        assert first.text.split("\n")[-1] == second.text.split("\n")[1]


# ---- Vector store ----------------------------------------------------------------------------
def test_index_round_trip_and_retrieval(chunks, tmp_path):
    settings = replace(SETTINGS, index_dir=tmp_path / "index", include_effective_dates=False)
    embedder = FakeEmbedder()
    assert build_index(chunks, settings, embedder) == len(chunks)
    assert build_index(chunks, settings, embedder) == len(chunks)    # rebuilding does not duplicate

    hits = Retriever(settings, embedder).retrieve("flat rate", k=3)
    assert len(hits) == 3
    assert "flat rate" in hits[0].chunk.text.lower()
    assert hits[0].chunk in chunks
    assert hits[0].similarity >= hits[-1].similarity

    with pytest.raises(IndexNotReadyError, match="Rebuild"):
        Retriever(replace(settings, embedding_model="another-model"), embedder)


def test_effective_dates_of_the_documents_found_are_added(chunks, tmp_path):
    settings = replace(SETTINGS, index_dir=tmp_path / "index")
    embedder = FakeEmbedder()
    build_index(chunks, settings, embedder)
    hits = Retriever(settings, embedder).retrieve("flat rate", k=3)
    top, added = hits[:3], hits[3:]
    documents = {h.chunk.document for h in top}
    assert {h.chunk.document for h in added} == documents
    assert all(h.chunk.section.endswith("Effective date") for h in added)
    assert any("1 January 2027" in h.chunk.text for h in added if h.chunk.document == PERSONAL)
    assert len({h.chunk.id for h in hits}) == len(hits)


def test_every_document_has_an_effective_date_section(chunks):
    assert {c.document for c in chunks if c.section in EFFECTIVE_DATE_SECTIONS} == set(POLICY_DOCUMENTS.values())


def test_missing_index_is_reported(tmp_path):
    with pytest.raises(IndexNotReadyError, match="build_index"):
        Retriever(replace(SETTINGS, index_dir=tmp_path / "missing"), FakeEmbedder())


# ---- Answers and citations -------------------------------------------------------------------
def test_answer_has_document_and_page_citation():
    response = PolicyAssistant(SETTINGS, FakeRetriever([_hit()]), FakeLLM(_draft())).ask("Maximum tenure?")
    assert response.covered
    assert response.answer == f"The tenure must not exceed 10 years. [{PERSONAL}, p. 8]"
    assert response.claims[0].sources[0].printed_page == 7


@pytest.mark.parametrize("draft", [_draft(page=30), _draft(excerpt=4), _draft(covered=False)])
def test_unsupported_answers_become_not_covered(draft):
    response = PolicyAssistant(SETTINGS, FakeRetriever([_hit()]), FakeLLM(draft)).ask("Maximum tenure?")
    assert (response.covered, response.answer, response.claims) == (False, NOT_COVERED, [])


def test_weak_retrieval_does_not_call_the_llm():
    llm = FakeLLM(_draft())
    response = PolicyAssistant(SETTINGS, FakeRetriever([_hit(similarity=0.3)]), llm).ask("How do I cook rice?")
    assert not response.covered and llm.calls == 0


def test_missing_key_is_reported():
    with pytest.raises(GeminiError, match="GEMINI_API_KEY"):
        GeminiClient(replace(SETTINGS, gemini_api_key=""))


class RefusingModels:
    """Stands in for the SDK and fails every call with one HTTP status."""

    def __init__(self, status):
        self.status, self.calls = status, 0

    def _fail(self, **kwargs):
        self.calls += 1
        raise errors.APIError(self.status, {"error": {"message": "refused", "status": "X"}})

    generate_content = embed_content = _fail


def test_the_judge_sends_one_request_only():
    client = GeminiClient(replace(SETTINGS, gemini_api_key="not-a-real-key"))
    assert client._generation_options().retry_options.attempts == 3
    assert client._generation_options(1).retry_options.attempts == 1


@pytest.mark.parametrize("status, expected", [(429, GeminiRateLimitError), (503, GeminiError)])
@pytest.mark.parametrize("use", [
    lambda c: c.embed_query("Tenure?"),
    lambda c: c.chat([], "system", []),
    lambda c: c.generate("prompt", "system", DraftAnswer),
])
def test_gemini_429_is_a_separate_error(status, expected, use):
    client = GeminiClient(replace(SETTINGS, gemini_api_key="not-a-real-key"))
    models = RefusingModels(status)
    client._client = SimpleNamespace(models=models)
    with pytest.raises(GeminiError) as caught:
        use(client)
    assert type(caught.value) is expected
    assert models.calls == 1


def test_refused_key_is_explained():
    client = GeminiClient(replace(SETTINGS, gemini_api_key="not-a-real-key"))

    def refuse(**kwargs):
        raise errors.APIError(400, {"error": {"message": "API key not valid.", "status": "INVALID_ARGUMENT"}})

    client._client = SimpleNamespace(models=SimpleNamespace(embed_content=refuse))
    with pytest.raises(GeminiError, match="refused the API key"):
        client.embed_query("Tenure?")


@pytest.mark.parametrize("path, body", [
    ("/ask", {"question": "Maximum tenure?"}), ("/agent", {"message": "Assess this."})])
def test_without_a_key_the_ai_endpoints_say_what_to_do(path, body):
    response = TestClient(app).post(path, json=body)
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "not_ready"
    assert "Add GEMINI_API_KEY to the .env file" in response.json()["detail"]["message"]


# ---- POST /ask -------------------------------------------------------------------------------
@pytest.fixture
def ask():
    client = TestClient(app)    # no lifespan: /ask does not need the risk model

    def call(llm, question="Maximum tenure?"):
        assistant = PolicyAssistant(SETTINGS, FakeRetriever([_hit()]), llm)
        app.dependency_overrides[get_policy_assistant] = lambda: assistant
        return client.post("/ask", json={"question": question})

    yield call
    app.dependency_overrides.clear()


def test_ask_endpoint(ask):
    response = ask(FakeLLM(_draft()))
    assert response.status_code == 200
    assert response.json()["claims"][0]["sources"][0]["page"] == 8


def test_ask_rejects_empty_question(ask):
    assert ask(FakeLLM(_draft()), question="").status_code == 422


def test_ask_reports_gemini_failure(ask):
    response = ask(FakeLLM(error=GeminiError("Generation request failed (ServerError 503).")))
    assert response.status_code == 502
    assert response.json()["detail"]["code"] == "policy_failed"


def test_ask_reports_the_gemini_rate_limit(ask):
    response = ask(FakeLLM(error=GeminiRateLimitError("The Gemini request limit was reached (429).")))
    assert response.status_code == 429
    assert response.json()["detail"]["code"] == "gemini_rate_limit"
