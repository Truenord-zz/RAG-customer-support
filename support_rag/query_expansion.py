from collections import Counter

import numpy as np

from support_rag.keyword_search import KeywordSearch

# The usual RM3 defaults, so nothing is tuned on our questions.
FEEDBACK_ARTICLES = 10
FEEDBACK_TERMS = 10
ORIGINAL_QUESTION_WEIGHT = 0.5


class ExpandedKeywordSearch(KeywordSearch):
    """BM25 with RM3: search once, add the most typical words of the best articles, and search again."""

    def __init__(self, articles):
        super().__init__(articles)
        self.term_counts = [Counter(terms) for terms in self._terms([article["contents"] for article in articles])]
        self.known_terms = set().union(*self.term_counts)

    def _terms(self, texts):
        tokenized = self._tokenize(texts)
        term_by_id = {term_id: term for term, term_id in tokenized.vocab.items()}
        return [[term_by_id[term_id] for term_id in term_ids] for term_ids in tokenized.ids]

    def _score(self, term_weights):
        scores = np.zeros(len(self.article_ids))
        for term, weight in term_weights.items():
            scores += weight * self.index.get_scores([term])
        return scores

    def _expand(self, question_weights):
        scores = self._score(question_weights)
        best_positions = np.argsort(-scores, kind="stable")[:FEEDBACK_ARTICLES]

        feedback_weights = Counter()
        for position in best_positions:
            article_terms = self.term_counts[position]
            for term, count in article_terms.items():
                feedback_weights[term] += scores[position] * count / article_terms.total()

        best_terms = dict(feedback_weights.most_common(FEEDBACK_TERMS))
        total_weight = sum(best_terms.values())
        if total_weight == 0:
            return question_weights

        expanded = Counter({term: ORIGINAL_QUESTION_WEIGHT * weight for term, weight in question_weights.items()})
        for term, weight in best_terms.items():
            expanded[term] += (1 - ORIGINAL_QUESTION_WEIGHT) * weight / total_weight
        return expanded

    def search(self, question, number_of_articles=100):
        question_terms = [term for term in self._terms([question])[0] if term in self.known_terms]
        if not question_terms:
            return self.article_ids[:number_of_articles]
        question_weights = {term: count / len(question_terms) for term, count in Counter(question_terms).items()}
        scores = self._score(self._expand(question_weights))
        return [self.article_ids[position] for position in np.argsort(-scores, kind="stable")[:number_of_articles]]
