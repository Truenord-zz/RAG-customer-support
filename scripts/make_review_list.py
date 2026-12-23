"""Pick answers for a person to check: 30 judged answers and 20 answers given without the correct articles."""

import json
import random
from pathlib import Path

import pandas as pd

RESULTS_FOLDER = Path("results")
RATINGS = [0.0, 0.25, 0.5, 0.75, 1.0]
ANSWERS_PER_RATING = 6


def pick_spread_over_ratings(answers, number_of_answers, random_generator):
    """Take equally many of each rating, and fill up from the rest when a rating is rare."""
    picked = []
    for rating in RATINGS:
        positions = list(answers.index[answers["factuality"] == rating])
        picked += random_generator.sample(positions, min(ANSWERS_PER_RATING, len(positions)))
    remaining = [position for position in answers.index if position not in picked]
    picked += random_generator.sample(remaining, number_of_answers - len(picked))
    return picked


def describe(answers, positions, prefix):
    return [
        {
            "id": f"{prefix}{number:02d}",
            "question": answers.at[position, "question"],
            "reference_answer": answers.at[position, "reference_answer"],
            "answer": answers.at[position, "answer"],
            "judge_factuality": answers.at[position, "factuality"],
        }
        for number, position in enumerate(positions, start=1)
    ]


if __name__ == "__main__":
    random_generator = random.Random(0)
    judged = pd.read_json(RESULTS_FOLDER / "answers_development_reranked.jsonl", lines=True)
    without_correct_articles = pd.read_json(
        RESULTS_FOLDER / "answers_development_reranked_without_correct_articles.jsonl", lines=True
    )
    judged = judged[~judged["declined"]]
    without_correct_articles = without_correct_articles[~without_correct_articles["declined"]]

    judged_positions = pick_spread_over_ratings(judged, 30, random_generator)
    random_generator.shuffle(judged_positions)
    other_positions = random_generator.sample(list(without_correct_articles.index), 20)

    items = describe(judged, judged_positions, "a") + describe(without_correct_articles, other_positions, "b")
    review_path = RESULTS_FOLDER / "review_items.json"
    review_path.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Saved {len(items)} answers in {review_path}")
