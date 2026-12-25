import pandas as pd
import pytest

from scripts.compare_answer_models import BudgetedLLM, answer_again, grade
from scripts.compare_answers import cause_of_weak_answer, compare
from scripts.check_newer_judge import BudgetedJudge, BudgetReached
from scripts.evaluate_answers import run, summarize
from support_rag.answering import ModelAnswer, answer_question
from support_rag.judging import Claim, Claims, Rating, judge_groundedness, rating_to_score
from support_rag.llm import CLAUDE_MODEL, CachedLLM, LLMError, LLMResult

ARTICLES = [
    {"id": "domain", "title": "Domains", "contents": "Connect a domain under Settings."},
    {"id": "refund", "title": "Refunds", "contents": "Request a refund within 14 days."},
]


class FakeLLM:
    model = CLAUDE_MODEL

    def __init__(self, *outputs):
        self.outputs = {type(output): output for output in outputs}
        self.prompts = []

    def ask(self, instructions, prompt, output_type):
        self.prompts.append(prompt)
        output = self.outputs[output_type]
        if isinstance(output, Exception):
            raise output
        return LLMResult(output, self.model, input_tokens=1_000_000, output_tokens=0, seconds=1.0)


def model_answer(text="Go to Settings [1].", sources=(1,), declined=False, reason=None):
    return ModelAnswer(answer=text, cited_sources=list(sources), declined=declined, decline_reason=reason)


def test_source_numbers_become_article_ids():
    answer, _ = answer_question("How?", ARTICLES, FakeLLM(model_answer("Ask within 14 days [2].", [2])))
    assert answer.cited_article_ids == ["refund"]
    assert not answer.declined


@pytest.mark.parametrize("text, sources", [("Go [3].", [3]), ("Go [7].", [1]), ("Go.", []), ("Go [0].", [0])])
def test_answer_with_missing_or_unknown_sources_is_rejected(text, sources):
    answer, _ = answer_question("How?", ARTICLES, FakeLLM(model_answer(text, sources)))
    assert answer.declined and answer.has_invalid_sources
    assert answer.text == ""


def test_model_may_decline():
    answer, _ = answer_question("How?", ARTICLES, FakeLLM(model_answer("", [], True, "Not covered.")))
    assert answer.declined and not answer.has_invalid_sources
    assert answer.decline_reason == "Not covered."


def test_judge_scores():
    assert [rating_to_score(rating) for rating in (1, 3, 5)] == [0, 0.5, 1]
    claims = Claims(claims=[Claim(claim="a", supported=True), Claim(claim="b", supported=False)])
    assert judge_groundedness("a b", ARTICLES, FakeLLM(claims))[0] == 0.5
    assert judge_groundedness("hi", ARTICLES, FakeLLM(Claims(claims=[])))[0] is None


def test_llm_answers_are_saved_and_reused(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-real-key")
    llm = CachedLLM(CLAUDE_MODEL, cache_folder=tmp_path)
    calls = []
    llm._call = lambda *request: calls.append(request) or (Rating(justification="ok", rating=4), 1_000_000, 1_000_000)

    first, second = [llm.ask("grade", "text", Rating) for _ in range(2)]
    assert len(calls) == 1
    assert second.from_cache and second.output == first.output
    assert second.cost_in_usd == pytest.approx(0.60)
    llm.ask("grade", "other text", Rating)
    assert len(calls) == 2


class FakeSearch:
    def search(self, question):
        return ["refund", "domain"]


QUESTION = {"question": "How?", "answer": "Under Settings.", "article_ids": ["refund"]}


def evaluate_with(llm, remove_correct_articles=False):
    article_by_id = {article["id"]: article for article in ARTICLES}
    return run([QUESTION], FakeSearch(), article_by_id, llm, llm, remove_correct_articles)


def test_correct_articles_are_removed_before_answering():
    llm = FakeLLM(model_answer("", [], True, "Not covered."), Rating(justification="ok", rating=1))
    rows = evaluate_with(llm, remove_correct_articles=True)
    assert rows[0]["retrieved_article_ids"] == ["domain"]
    assert "14 days" not in llm.prompts[0]
    assert summarize(rows)["declined"] == 1.0


def test_full_evaluation_of_one_answer():
    claims = Claims(claims=[Claim(claim="a", supported=True)])
    rows = evaluate_with(FakeLLM(model_answer(), Rating(justification="ok", rating=3), claims))
    summary = summarize(rows)
    assert summary["factuality, answered"] == summary["context recall"] == 0.5
    assert summary["groundedness"] == 1.0
    assert summary["judge cost USD"] == pytest.approx(0.30)
    assert rows[0]["judge"] == CLAUDE_MODEL


def test_a_failed_call_is_counted_and_does_not_stop_the_run():
    class RefusingLLM(FakeLLM):
        def ask(self, *request):
            raise LLMError("refusal")

    summary = summarize(evaluate_with(RefusingLLM()))
    assert summary["failed"] == 1 and summary["questions"] == 0


def saved_answers(**columns):
    return pd.DataFrame({"question": ["a", "b", "c"], **columns}).set_index("question")


def test_comparison_counts_declined_as_zero_and_uses_shared_questions():
    answers = saved_answers(factuality=[1.0, None, 0.5], context_recall=[1.0, 0.0, 0.5])
    baseline = saved_answers(factuality=[0.5, 0.0, 1.0], context_recall=[1.0, 0.0, 0.5]).drop("c")
    table = compare(answers, baseline)
    assert table.at["factuality", "score"] == 0.5
    assert table.at["factuality", "difference"] == 0.25
    assert table.at["context_recall", "difference"] == 0


@pytest.mark.parametrize("declined, factuality, context_recall, expected", [
    (False, 0.75, 0.0, None),
    (True, None, 0.25, "search did not find enough, declined"),
    (False, 0.25, 0.25, "search did not find enough, answered"),
    (True, None, 0.5, "declined, although the articles held the answer"),
    (False, 0.0, 1.0, "poor answer from good articles"),
])
def test_cause_of_weak_answer(declined, factuality, context_recall, expected):
    answer = {"declined": declined, "factuality": factuality, "context_recall": context_recall}
    assert cause_of_weak_answer(answer) == expected


def test_newer_judge_stops_at_the_cost_limit():
    # Each fake call costs 0.10 USD.
    judge = BudgetedJudge(FakeLLM(Rating(justification="ok", rating=4)), max_cost=0.15)
    item = {"question": "How?", "reference_answer": "Settings.", "answer": "Settings [1]."}
    assert judge.grade(item)["factuality"] == 0.75
    judge.grade(item)
    with pytest.raises(BudgetReached):
        judge.grade(item)


def test_another_model_answers_from_the_same_articles():
    row = {
        "question": "How?",
        "reference_answer": "Settings.",
        "correct_article_ids": ["domain"],
        "retrieved_article_ids": ["refund", "domain"],
        "search_seconds": 0.5,
        "context_recall": 1.0,
    }
    llm = BudgetedLLM(FakeLLM(model_answer("Go to Settings [2].", [2]), Rating(justification="ok", rating=5)), max_cost=1)
    new_row = answer_again(row, {article["id"]: article for article in ARTICLES}, llm)
    grade(new_row, llm)
    assert new_row["cited_article_ids"] == ["domain"]
    assert new_row["total_seconds"] == 1.5
    assert new_row["factuality_by_judge"] == {CLAUDE_MODEL: 1.0}
    assert llm.cost == pytest.approx(0.2)
