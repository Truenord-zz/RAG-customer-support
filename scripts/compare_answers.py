"""Compare two saved evaluations question by question. Reads the files from evaluate_answers.py and calls no model."""

import argparse
from pathlib import Path

import pandas as pd

from support_rag.evaluation import paired_bootstrap_interval

RESULTS_FOLDER = Path("results")


def load_answers(split, name):
    answers = pd.read_json(RESULTS_FOLDER / f"answers_{split}_{name}.jsonl", lines=True)
    if "error" in answers:
        answers = answers[answers["error"].isna()]
    return answers.set_index("question")


def outcome(answer):
    if answer["declined"]:
        return "declined"
    if answer["factuality"] >= 0.75:
        return "good"
    return "partly right" if answer["factuality"] == 0.5 else "poor"


def cause_of_weak_answer(answer):
    """Say which step failed. A Context Recall below 0.5 means that the search did not find enough."""
    if outcome(answer) in ("good", "partly right"):
        return None
    if answer["context_recall"] < 0.5:
        return "search did not find enough, " + ("declined" if answer["declined"] else "answered")
    return "declined, although the articles held the answer" if answer["declined"] else "poor answer from good articles"


def compare(answers, baseline):
    """Mean difference and 95% interval on the questions that both runs completed."""
    shared_questions = answers.index.intersection(baseline.index)
    rows = {}
    for metric in ["factuality", "context_recall"]:
        # A declined question has no Factuality and counts as 0.
        scores = answers.loc[shared_questions, metric].fillna(0)
        baseline_scores = baseline.loc[shared_questions, metric].fillna(0)
        low, high = paired_bootstrap_interval(scores, baseline_scores)
        rows[metric] = {
            "score": scores.mean(),
            "baseline": baseline_scores.mean(),
            "difference": (scores - baseline_scores).mean(),
            "low": low,
            "high": high,
        }
    return pd.DataFrame(rows).T


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["development", "final-test"], default="development")
    parser.add_argument("--search", default="tuned")
    parser.add_argument("--baseline", default="bm25")
    arguments = parser.parse_args()

    names = [arguments.baseline, arguments.search, f"{arguments.search}_without_correct_articles"]
    answers = {name: load_answers(arguments.split, name) for name in names}

    print("Questions per outcome")
    print(pd.DataFrame({name: table.apply(outcome, axis=1).value_counts() for name, table in answers.items()}).to_string())
    print(f"\n{arguments.search} against {arguments.baseline}")
    print(compare(answers[arguments.search], answers[arguments.baseline]).round(3).to_string())
    print(f"\nWeak answers from {arguments.search}")
    print(answers[arguments.search].apply(cause_of_weak_answer, axis=1).value_counts().to_string())
