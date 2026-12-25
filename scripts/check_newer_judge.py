"""Grade the saved final-test answers again with a newer judge. The answers and the GPT-4o grades are not changed.

The new judge first grades the 30 answers that a person has rated, and then every final-test answer.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import pandas as pd

from scripts.compare_answers import compare, load_answers, outcome
from scripts.compare_judge import compare as compare_with_person
from support_rag.judging import judge_factuality
from support_rag.llm import NEWER_GPT_MODEL, CachedLLM

RESULTS_FOLDER = Path("results")
RESULTS_PATH = RESULTS_FOLDER / f"newer_judge_{NEWER_GPT_MODEL}.json"
MAX_COST_IN_USD = 5.00
# Calls that are already running can still finish, so stop a little early.
SAFETY_MARGIN_IN_USD = 0.20
SIMULTANEOUS_QUESTIONS = 4


class BudgetReached(Exception):
    pass


class BudgetedJudge:
    """Counts what every grade cost, also the saved ones, and stops before the limit."""

    def __init__(self, llm, max_cost=MAX_COST_IN_USD - SAFETY_MARGIN_IN_USD):
        self.llm = llm
        self.max_cost = max_cost
        self.cost = 0.0
        self.lock = Lock()

    def grade(self, item):
        with self.lock:
            if self.cost >= self.max_cost:
                raise BudgetReached(f"Stopped at {self.cost:.2f} USD")
        score, result = judge_factuality(item["question"], item["reference_answer"], item["answer"], self.llm)
        with self.lock:
            self.cost += result.cost_in_usd
        return {"factuality": score, "reason": result.output.justification}

    def grade_all(self, items):
        with ThreadPoolExecutor(SIMULTANEOUS_QUESTIONS) as executor:
            return list(executor.map(self.grade, items))


def grade_final_test(name, judge):
    """The same rows as the final test, with the new Factuality. Declined questions have none, as before."""
    rows = load_answers("final-test", name)
    answered = rows[~rows["declined"].astype(bool)].reset_index()
    grades = judge.grade_all(answered.to_dict("records"))
    new_scores = pd.Series([grade["factuality"] for grade in grades], index=answered["question"])
    return rows.assign(factuality=new_scores.reindex(rows.index)), dict(zip(answered["question"], grades))


if __name__ == "__main__":
    judge = BudgetedJudge(CachedLLM(NEWER_GPT_MODEL))

    review_items = json.loads((RESULTS_FOLDER / "review_items.json").read_text(encoding="utf-8"))
    review = json.loads((RESULTS_FOLDER / "human_ratings.json").read_text(encoding="utf-8"))
    review_items = [item for item in review_items if item["id"] in review["factuality_ratings"]]
    review_grades = judge.grade_all(review_items)
    ratings = pd.DataFrame(
        {
            "person": [review["factuality_ratings"][item["id"]] for item in review_items],
            "judge": [round(grade["factuality"] * 4 + 1) for grade in review_grades],
        }
    )
    print(f"{NEWER_GPT_MODEL} against a person")
    print(pd.Series(compare_with_person(ratings)).to_string())
    print(f"Cost so far: {judge.cost:.2f} USD")

    tables, saved_grades = {}, {}
    for name in ["bm25", "tuned"]:
        tables[name], saved_grades[name] = grade_final_test(name, judge)

    print("\nFinal test, questions per outcome")
    print(pd.DataFrame({name: table.apply(outcome, axis=1).value_counts() for name, table in tables.items()}).to_string())
    print("\ntuned against bm25")
    print(compare(tables["tuned"], tables["bm25"]).loc[["factuality"]].round(3).to_string())
    print(f"\nTotal cost: {judge.cost:.2f} USD")

    saved = {
        "judge": NEWER_GPT_MODEL,
        "cost_in_usd": round(judge.cost, 4),
        "rated_by_person": {item["id"]: grade for item, grade in zip(review_items, review_grades)},
        "final_test": saved_grades,
    }
    RESULTS_PATH.write_text(json.dumps(saved, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Saved every grade in {RESULTS_PATH}")
