"""Would the assistant improve if it declined when the re-ranker's best score is low? Reuses saved answers, calls no LLM."""

import numpy as np
import pandas as pd

from scripts.compare_answers import load_answers, outcome
from support_rag.data import load_articles, load_development_questions
from support_rag.keyword_search import KeywordSearch
from support_rag.reranking import TUNED_MODEL_PATH, RerankedSearch, load_reranker
from support_rag.semantic_search import SemanticSearch

ALLOWED_LOSS_OF_GOOD_ANSWERS = [0.05, 0.10, 0.20]
FOLDS = 5
REPEATS = 20


def best_scores(questions):
    """The best re-ranker score for each question, with and without the correct articles."""
    articles = load_articles()
    search = RerankedSearch(KeywordSearch(articles), SemanticSearch(articles), load_reranker(TUNED_MODEL_PATH), 20)
    rows = []
    for question in questions:
        candidates = search.find_candidates(question["question"])
        scores = search.reranker.predict([(question["question"], text) for _, text in candidates], show_progress_bar=False)
        hidden = [score for score, (article_id, _) in zip(scores, candidates) if article_id not in question["article_ids"]]
        rows.append({"question": question["question"], "normal": float(max(scores)), "hidden": float(max(hidden))})
    return pd.DataFrame(rows).set_index("question")


def ranking_quality(positive, negative):
    """Chance that a random positive scores higher than a random negative. 0.5 is a coin toss."""
    difference = np.asarray(positive)[:, None] - np.asarray(negative)[None, :]
    return (difference > 0).mean() + (difference == 0).mean() / 2


def count(table, threshold):
    normal_below = table["normal"] < threshold
    hidden_below = table["hidden"] < threshold
    return {
        "normal, good lost": (normal_below & (table["normal_outcome"] == "good")).sum(),
        "normal, partly lost": (normal_below & (table["normal_outcome"] == "partly right")).sum(),
        "normal, poor avoided": (normal_below & (table["normal_outcome"] == "poor")).sum(),
        "hidden, good lost": (hidden_below & (table["hidden_outcome"] == "good")).sum(),
        "hidden, poor avoided": (hidden_below & (table["hidden_outcome"] == "poor")).sum(),
        "hidden, declined": (hidden_below | (table["hidden_outcome"] == "declined")).sum(),
    }


def cross_validate(table, allowed_loss):
    """Choose the threshold on four fifths of the questions and count on the rest."""
    totals = []
    for repeat in range(REPEATS):
        folds = np.random.default_rng(repeat).permutation(len(table)) % FOLDS
        counts = []
        for fold in range(FOLDS):
            training = table[folds != fold]
            good_scores = training.loc[training["normal_outcome"] == "good", "normal"]
            counts.append(count(table[folds == fold], good_scores.quantile(allowed_loss)))
        totals.append(pd.DataFrame(counts).sum())
    return pd.DataFrame(totals).mean()


if __name__ == "__main__":
    table = best_scores(load_development_questions())
    for setting, name in [("normal", "tuned"), ("hidden", "tuned_without_correct_articles")]:
        table[f"{setting}_outcome"] = load_answers("development", name).apply(outcome, axis=1)

    for setting in ["normal", "hidden"]:
        outcomes = table[f"{setting}_outcome"]
        quality = ranking_quality(table.loc[outcomes == "good", setting], table.loc[outcomes == "poor", setting])
        print(f"{setting}: {outcomes.value_counts().to_dict()}, good scores above poor: {quality:.2f}")
    print(f"scores with above scores without the correct articles: {ranking_quality(table['normal'], table['hidden']):.2f}")

    good_scores = table.loc[table["normal_outcome"] == "good", "normal"]
    same_questions = {f"{loss:.0%}": count(table, good_scores.quantile(loss)) for loss in ALLOWED_LOSS_OF_GOOD_ANSWERS}
    new_questions = {f"{loss:.0%}": cross_validate(table, loss) for loss in ALLOWED_LOSS_OF_GOOD_ANSWERS}
    print("\nThreshold chosen and counted on the same questions")
    print(pd.DataFrame(same_questions).to_string())
    print("\nCounted on questions that were not used to choose it")
    print(pd.DataFrame(new_questions).round(1).to_string())
