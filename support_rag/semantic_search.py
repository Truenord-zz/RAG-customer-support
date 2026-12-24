import hashlib
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from support_rag.chunking import split_into_chunks

MODEL_NAME = "intfloat/e5-large-v2"
# Made by scripts/train_embeddings.py.
TUNED_MODEL_PATH = "cache/tuned_e5"
CACHE_FOLDER = Path("cache")


class SemanticSearch:
    """E5 embeddings over chunks, where an article is ranked by its best chunk."""

    def __init__(self, articles, model_name=MODEL_NAME):
        self.model = SentenceTransformer(model_name)
        self.model_version = model_name
        weights_path = Path(model_name) / "model.safetensors"
        if weights_path.exists():
            # A model trained again keeps its name, so its embeddings must be told apart by the time it was saved.
            self.model_version += str(weights_path.stat().st_mtime_ns)
        self.chunks = split_into_chunks(articles, self.model.tokenizer)
        self.chunk_embeddings = self._load_or_create_embeddings()

    def _load_or_create_embeddings(self):
        passages = ["passage: " + chunk["text"] for chunk in self.chunks]

        # The file name depends on the content, so new chunks never reuse old embeddings.
        content_to_hash = self.model_version + "\n".join(passages)
        content_hash = hashlib.sha256(content_to_hash.encode("utf-8")).hexdigest()[:12]
        embeddings_path = CACHE_FOLDER / f"embeddings_{content_hash}.npy"

        if embeddings_path.exists():
            return np.load(embeddings_path)

        print(f"Embedding {len(passages)} chunks on {self.model.device}")
        embeddings = self.model.encode(passages, normalize_embeddings=True, show_progress_bar=True)
        CACHE_FOLDER.mkdir(exist_ok=True)
        np.save(embeddings_path, embeddings)
        return embeddings

    def best_chunk_by_article(self, question):
        """Map every article id to the text of its best chunk, with the best article first."""
        question_embedding = self.model.encode("query: " + question, normalize_embeddings=True)
        similarity_scores = self.chunk_embeddings @ question_embedding
        chunk_positions_best_first = np.argsort(-similarity_scores)

        best_chunks = {}
        for chunk_position in chunk_positions_best_first:
            chunk = self.chunks[chunk_position]
            if chunk["article_id"] not in best_chunks:
                best_chunks[chunk["article_id"]] = chunk["text"]
        return best_chunks

    def search(self, question, number_of_articles=100):
        return list(self.best_chunk_by_article(question))[:number_of_articles]
