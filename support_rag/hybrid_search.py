from collections import defaultdict

RANK_CONSTANT = 60


def reciprocal_rank_fusion(rankings):
    fused_scores = defaultdict(float)
    for ranked_article_ids in rankings:
        for rank, article_id in enumerate(ranked_article_ids, start=1):
            fused_scores[article_id] += 1 / (RANK_CONSTANT + rank)

    return sorted(fused_scores, key=fused_scores.get, reverse=True)


class HybridSearch:
    def __init__(self, keyword_search, semantic_search):
        self.keyword_search = keyword_search
        self.semantic_search = semantic_search

    def search(self, question, number_of_articles=100):
        keyword_ranking = self.keyword_search.search(question, number_of_articles)
        semantic_ranking = self.semantic_search.search(question, number_of_articles)
        fused_ranking = reciprocal_rank_fusion([keyword_ranking, semantic_ranking])
        return fused_ranking[:number_of_articles]
