import math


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
