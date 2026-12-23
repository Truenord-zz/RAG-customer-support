import math

import numpy as np


def recall_at_k(ranked_article_ids, relevant_article_ids, k):
    relevant_articles = set(relevant_article_ids)
    retrieved_articles = set(ranked_article_ids[:k])
    found_articles = relevant_articles & retrieved_articles
    return len(found_articles) / len(relevant_articles)


def ndcg_at_k(ranked_article_ids, relevant_article_ids, k):
    relevant_articles = set(relevant_article_ids)

    discounted_gain = 0.0
    for position, article_id in enumerate(ranked_article_ids[:k], start=1):
        if article_id in relevant_articles:
            discounted_gain += 1 / math.log2(position + 1)

    ideal_discounted_gain = 0.0
    number_of_ideal_hits = min(len(relevant_articles), k)
    for position in range(1, number_of_ideal_hits + 1):
        ideal_discounted_gain += 1 / math.log2(position + 1)

    return discounted_gain / ideal_discounted_gain


def paired_bootstrap_interval(scores, other_scores, number_of_samples=10_000, seed=0):
    """95% interval for the mean difference between two methods on the same questions."""
    differences = np.asarray(scores) - np.asarray(other_scores)
    random_generator = np.random.default_rng(seed)
    sampled_positions = random_generator.integers(len(differences), size=(number_of_samples, len(differences)))
    mean_differences = differences[sampled_positions].mean(axis=1)
    low, high = np.percentile(mean_differences, [2.5, 97.5])
    return low, high
