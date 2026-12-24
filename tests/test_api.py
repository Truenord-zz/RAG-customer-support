import pytest
from fastapi.testclient import TestClient

from support_rag.answering import ModelAnswer
from support_rag.api import create_app
from support_rag.assistant import SupportAssistant
from support_rag.llm import CLAUDE_MODEL, LLMError, LLMResult

ARTICLES = [
    {"id": "domain", "title": "Domains", "url": "https://example.com/domain", "contents": "Connect a domain."},
    {"id": "refund", "title": "Refunds", "url": "https://example.com/refund", "contents": "Ask within 14 days."},
]


class FakeSearch:
    def find_candidates(self, question):
        return [("domain", "Connect a domain."), ("refund", "Ask within 14 days.")]

    def rerank(self, question, candidates):
        return ["domain", "refund"]


class FakeLLM:
    def __init__(self, output):
        self.output = output

    def ask(self, instructions, prompt, output_type):
        if isinstance(self.output, Exception):
            raise self.output
        return LLMResult(self.output, CLAUDE_MODEL, 1, 1, seconds=0.1)


def ask(output, question="How do I get a refund?"):
    app = create_app(lambda: SupportAssistant(ARTICLES, FakeSearch(), FakeLLM(output)))
    with TestClient(app) as client:
        return client.post("/ask", json={"question": question})


def test_answer_has_only_the_cited_sources_with_their_numbers():
    output = ModelAnswer(answer="Ask within 14 days [2].", cited_sources=[2], declined=False, decline_reason=None)
    result = ask(output).json()
    assert result["answer"] == "Ask within 14 days [2]."
    assert result["sources"] == [
        {"number": 2, "article_id": "refund", "title": "Refunds", "url": "https://example.com/refund"}
    ]
    assert set(result["milliseconds"]) == {"search", "rerank", "answer", "total"}


def test_declined_answer_has_a_reason_and_no_sources():
    output = ModelAnswer(answer="", cited_sources=[], declined=True, decline_reason="Not covered.")
    result = ask(output).json()
    assert result["declined"] and result["decline_reason"] == "Not covered." and result["sources"] == []


@pytest.mark.parametrize("question", ["", "   ", "x" * 1001])
def test_invalid_question_is_rejected(question):
    assert ask(LLMError("never called"), question).status_code == 422


def test_a_failing_model_gives_an_error_without_details():
    response = ask(LLMError("secret account details"))
    assert response.status_code == 502
    assert "secret" not in response.text


def test_page_is_served():
    with TestClient(create_app(lambda: None)) as client:
        assert "Wix support assistant" in client.get("/").text


def test_demo_works_without_the_trained_model(tmp_path, monkeypatch):
    from support_rag import reranking

    monkeypatch.setattr(reranking, "TUNED_MODEL_PATH", str(tmp_path / "missing"))
    assert reranking.find_small_model() == reranking.SMALL_MODEL_NAME
    monkeypatch.setattr(reranking, "TUNED_MODEL_PATH", str(tmp_path))
    assert reranking.find_small_model() == str(tmp_path)
