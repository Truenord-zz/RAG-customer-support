"""Let Claude Sonnet 5.6 answer the final-test questions from the same articles that Haiku 5.5 was given.

Only the model that writes the answer is different. The search is not run again. Both judges grade the new answers.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import pandas as pd

from scripts.compare_answers import compare, load_answers, outcome
from support_rag.answering import answer_question
from support_rag.data import load_articles
from support_rag.judging import judge_factuality
from support_rag.llm import GPT_MODEL, LARGER_CLAUDE_MODEL, NEWER_GPT_MODEL, CachedLLM, LLMError

RESULTS_FOLDER = Path("results")
RESULTS_PATH = RESULTS_FOLDER / "answers_final-test_tuned_sonnet.jsonl"
MAX_COST_IN_USD = {LARGER_CLAUDE_MODEL: 9.00, GPT_MODEL: 4.00, NEWER_GPT_MODEL: 4.00}
# Calls that are already running can still finish, so stop a little early.
SAFETY_MARGIN_IN_USD = 0.20
QUESTIONS_IN_TRIAL = 10
SIMULTANEOUS_QUESTIONS = 4


class BudgetReached(Exception):
    pass


class BudgetedLLM:
    """Counts what every call cost, also the saved ones, and stops before the limit."""

    def __init__(self, llm, max_cost):
        self.llm = llm
        self.model = llm.model
        self.max_cost = max_cost
        self.cost = 0.0
        self.lock = Lock()

    def ask(self, instructions, prompt, output_type):
        with self.lock:
            if self.cost >= self.max_cost - SAFETY_MARGIN_IN_USD:
                raise BudgetReached(f"{self.model} stopped at {self.cost:.2f} USD")
        result = self.llm.ask(instructions, prompt, output_type)
        with self.lock:
            self.cost += result.cost_in_usd
        return result


def answer_again(row, article_by_id, llm):
    """The saved row with a new answer. The question, the articles and the search time stay the same."""
    unchanged = ["question", "reference_answer", "correct_article_ids", "retrieved_article_ids"]
    new_row = {key: row[key] for key in unchanged}
    articles = [article_by_id[article_id] for article_id in row["retrieved_article_ids"]]
    try:
        answer, result = answer_question(row["question"], articles, llm)
    except LLMError as error:
        return {**new_row, "error": str(error)}
    return {
        **new_row,
        "model": llm.model,
        "answer": answer.text,
        "declined": answer.declined,
        "decline_reason": answer.decline_reason,
        "invalid_sources": answer.has_invalid_sources,
        "cited_article_ids": answer.cited_article_ids,
        "search_seconds": row["search_seconds"],
        "total_seconds": row["search_seconds"] + result.seconds,
        "answer_cost": result.cost_in_usd,
        # Context Recall grades only the articles, and they are the same.
        "context_recall": row["context_recall"],
    }


def grade(row, llm):
    if "error" in row or row["declined"]:
        return
    score, result = judge_factuality(row["question"], row["reference_answer"], row["answer"], llm)
    row.setdefault("factuality_by_judge", {})[llm.model] = score
    row.setdefault("reason_by_judge", {})[llm.model] = result.output.justification


def run_all(function, rows, *arguments):
    with ThreadPoolExecutor(SIMULTANEOUS_QUESTIONS) as executor:
        return list(executor.map(lambda row: function(row, *arguments), rows))


def load_haiku_answers(name, judge):
    table = load_answers("final-test", name)
    if judge == NEWER_GPT_MODEL:
        saved = json.loads((RESULTS_FOLDER / f"newer_judge_{judge}.json").read_text(encoding="utf-8"))
        scores = pd.Series({question: grade["factuality"] for question, grade in saved["final_test"][name].items()})
        table = table.assign(factuality=scores.reindex(table.index))
    return table


def print_comparison(rows, judge):
    sonnet = pd.DataFrame([row for row in rows if "error" not in row]).set_index("question")
    # A declined question has no grades, and pandas fills the gap with NaN instead of a dict.
    scores = [grades[judge] if isinstance(grades, dict) else None for grades in sonnet["factuality_by_judge"]]
    sonnet["factuality"] = pd.Series(scores, index=sonnet.index, dtype=float)
    tables = {
        "BM25 + Haiku": load_haiku_answers("bm25", judge),
        "ours + Haiku": load_haiku_answers("tuned", judge),
        "ours + Sonnet": sonnet,
    }
    print(f"\nJudge: {judge}")
    outcomes = {name: table.apply(outcome, axis=1).value_counts() for name, table in tables.items()}
    print(pd.DataFrame(outcomes).to_string())
    for baseline in ["ours + Haiku", "BM25 + Haiku"]:
        print(f"ours + Sonnet against {baseline}")
        print(compare(sonnet, tables[baseline]).loc[["factuality"]].round(3).to_string())


if __name__ == "__main__":
    article_by_id = {article["id"]: article for article in load_articles()}
    haiku_rows = [
        json.loads(line)
        for line in (RESULTS_FOLDER / "answers_final-test_tuned.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    answer_llm, *judges = [BudgetedLLM(CachedLLM(model), limit) for model, limit in MAX_COST_IN_USD.items()]

    # A half-finished run is worth nothing, so a small trial shows the price first.
    run_all(answer_again, haiku_rows[:QUESTIONS_IN_TRIAL], article_by_id, answer_llm)
    expected_cost = answer_llm.cost / QUESTIONS_IN_TRIAL * len(haiku_rows)
    print(f"{QUESTIONS_IN_TRIAL} answers cost {answer_llm.cost:.2f} USD. All of them: about {expected_cost:.2f} USD")
    if expected_cost > MAX_COST_IN_USD[LARGER_CLAUDE_MODEL] - SAFETY_MARGIN_IN_USD:
        raise SystemExit("That is above the limit, so nothing more was run.")

    answer_llm.cost = 0.0  # the trial answers are saved and are counted again below
    rows = run_all(answer_again, haiku_rows, article_by_id, answer_llm)
    for judge in judges:
        run_all(grade, rows, judge)

    RESULTS_PATH.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    print(f"Failed questions: {sum('error' in row for row in rows)}")
    print(f"Median seconds: {pd.Series([row['total_seconds'] for row in rows if 'error' not in row]).median():.1f}")
    for judge in judges:
        print_comparison(rows, judge.model)
    for llm in [answer_llm, *judges]:
        print(f"{llm.model}: {llm.cost:.2f} USD")
    print(f"Saved every answer in {RESULTS_PATH}")
