"""Compare the LLM judge with a person who rated the same answers without seeing the judge's scores."""

import argparse
import json
from pathlib import Path

import pandas as pd

from support_rag.judging import judge_factuality
from support_rag.llm import GPT_MODEL, CachedLLM

RESULTS_FOLDER = Path("results")


def compare(ratings):
    difference = ratings["person"] - ratings["judge"]
    both_say_good = (ratings["person"] >= 4) == (ratings["judge"] >= 4)
    return {
        "answers": len(ratings),
        "same rating": int((difference == 0).sum()),
        "at most one apart": int((difference.abs() <= 1).sum()),
        "agree on good (4-5) or not": int(both_say_good.sum()),
        "judge stricter": int((difference > 0).sum()),
        "judge more lenient": int((difference < 0).sum()),
        "mean, person": round(ratings["person"].mean(), 2),
        "mean, judge": round(ratings["judge"].mean(), 2),
    }


def rate_with_gpt(item, llm):
    score, _ = judge_factuality(item["question"], item["reference_answer"], item["answer"], llm)
    return score


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--judge", choices=["haiku", "gpt-4o"], default="haiku", help="gpt-4o costs about 0.10 USD")
    arguments = parser.parse_args()

    review_items = json.loads((RESULTS_FOLDER / "review_items.json").read_text(encoding="utf-8"))
    review = json.loads((RESULTS_FOLDER / "human_ratings.json").read_text(encoding="utf-8"))

    review_items = [item for item in review_items if item["id"] in review["factuality_ratings"]]
    if arguments.judge == "gpt-4o":
        gpt = CachedLLM(GPT_MODEL)
        for item in review_items:
            item["judge_factuality"] = rate_with_gpt(item, gpt)

    ratings = pd.DataFrame(
        {
            "id": item["id"],
            "person": review["factuality_ratings"][item["id"]],
            "judge": round(item["judge_factuality"] * 4 + 1),
        }
        for item in review_items
    )
    has_good_reference = ~ratings["id"].isin(review["bad_reference_answers"])
    table = pd.DataFrame({"all": compare(ratings), "without bad references": compare(ratings[has_good_reference])})
    print(table.to_string())
