import time
from threading import Lock

from support_rag.answering import NUMBER_OF_SOURCES, answer_question


class SupportAssistant:
    """Finds articles, answers from them and reports how long each step took."""

    def __init__(self, articles, search_method, llm):
        self.article_by_id = {article["id"]: article for article in articles}
        self.search_method = search_method
        self.llm = llm
        self.gpu_lock = Lock()

    def ask(self, question):
        start_time = time.perf_counter()
        with self.gpu_lock:
            candidates = self.search_method.find_candidates(question)
            search_end_time = time.perf_counter()
            ranking = self.search_method.rerank(question, candidates)
            rerank_end_time = time.perf_counter()

        articles = [self.article_by_id[article_id] for article_id in ranking[:NUMBER_OF_SOURCES]]
        answer, result = answer_question(question, articles, self.llm)
        answer_end_time = time.perf_counter()

        return {
            "answer": answer.text,
            "declined": answer.declined,
            "decline_reason": answer.decline_reason,
            "sources": [
                {"number": number, "article_id": article["id"], "title": article["title"], "url": article["url"]}
                for number, article in enumerate(articles, start=1)
                if article["id"] in answer.cited_article_ids
            ],
            "milliseconds": {
                "search": round((search_end_time - start_time) * 1000),
                "rerank": round((rerank_end_time - search_end_time) * 1000),
                "answer": round((answer_end_time - rerank_end_time) * 1000),
                "total": round((answer_end_time - start_time) * 1000),
            },
            "answer_from_cache": result.from_cache,
        }
