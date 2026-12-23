import hashlib
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from support_rag.chunking import split_into_chunks

MODEL_NAME = "intfloat/e5-large-v2"
CACHE_FOLDER = Path("cache")


class SemanticSearch:
    """E5 embeddings over chunks, where an article is ranked by its best chunk."""

    def __init__(self, articles):
        self.model = SentenceTransformer(MODEL_NAME)
        self.chunks = split_into_chunks(articles, self.model.tokenizer)
        self.chunk_embeddings = self._load_or_create_embeddings()

    def _load_or_create_embeddings(self):
        passages = ["passage: " + chunk["text"] for chunk in self.chunks]

        # The file name depends on the content, so new chunks never reuse old embeddings.
        content_to_hash = MODEL_NAME + "\n".join(passages)
        content_hash = hashlib.sha256(content_to_hash.encode("utf-8")).hexdigest()[:12]
        embeddings_path = CACHE_FOLDER / f"embeddings_{content_hash}.npy"

        if embeddings_path.exists():
            return np.load(embeddings_path)

        print(f"Embedding {len(passages)} chunks on {self.model.device}")
        embeddings = self.model.encode(passages, normalize_embeddings=True, show_progress_bar=True)
        CACHE_FOLDER.mkdir(exist_ok=True)
        np.save(embeddings_path, embeddings)
        return embeddings

    def search(self, question, number_of_articles=100):
        question_embedding = self.model.encode("query: " + question, normalize_embeddings=True)
        similarity_scores = self.chunk_embeddings @ question_embedding
        chunk_positions_best_first = np.argsort(-similarity_scores)

        ranked_article_ids = []
        seen_article_ids = set()
        for chunk_position in chunk_positions_best_first:
            article_id = self.chunks[chunk_position]["article_id"]
            if article_id in seen_article_ids:
                continue
            seen_article_ids.add(article_id)
            ranked_article_ids.append(article_id)
            if len(ranked_article_ids) == number_of_articles:
                break

        return ranked_article_ids
