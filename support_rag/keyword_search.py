import bm25s
import Stemmer


class KeywordSearch:
    """BM25 over whole articles."""

    def __init__(self, articles):
        self.article_ids = [article["id"] for article in articles]
        self.stemmer = Stemmer.Stemmer("english")

        article_texts = [article["contents"] for article in articles]
        self.index = bm25s.BM25()
        self.index.index(self._tokenize(article_texts), show_progress=False)

    def _tokenize(self, texts):
        return bm25s.tokenize(texts, stopwords="en", stemmer=self.stemmer, show_progress=False)

    def search(self, question, number_of_articles=100):
        number_of_articles = min(number_of_articles, len(self.article_ids))
        article_positions, _ = self.index.retrieve(
            self._tokenize([question]), k=number_of_articles, show_progress=False
        )
        return [self.article_ids[position] for position in article_positions[0]]
