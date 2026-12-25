import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, StringConstraints

PAGE_PATH = Path(__file__).parent / "page.html"

logger = logging.getLogger(__name__)


class Question(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=1000)]


def load_assistant():
    # Imported here, so the tests can use the API without loading the models.
    from support_rag.assistant import SupportAssistant
    from support_rag.data import load_articles
    from support_rag.keyword_search import KeywordSearch
    from support_rag.llm import LARGER_CLAUDE_MODEL, CachedLLM
    from support_rag.reranking import RerankedSearch, find_small_model, load_reranker
    from support_rag.semantic_search import SemanticSearch

    articles = load_articles()
    search_method = RerankedSearch(
        KeywordSearch(articles), SemanticSearch(articles), load_reranker(find_small_model()), number_of_candidates=20
    )
    search_method.search("How do I connect my domain?")  # warm up, so the first visitor does not wait
    return SupportAssistant(articles, search_method, CachedLLM(LARGER_CLAUDE_MODEL))


def create_app(assistant_loader=load_assistant):
    @asynccontextmanager
    async def lifespan(app):
        app.state.assistant = assistant_loader()
        yield

    app = FastAPI(title="Customer support RAG", lifespan=lifespan)

    @app.get("/", include_in_schema=False)
    def page():
        return FileResponse(PAGE_PATH, media_type="text/html")

    @app.post("/ask")
    def ask(question: Question, request: Request):
        try:
            return request.app.state.assistant.ask(question.question)
        except Exception as error:
            # The details can hold account information, so they go to the log and not to the visitor.
            logger.exception("Could not answer")
            raise HTTPException(502, "The language model could not answer right now. Please try again.") from error

    return app


app = create_app()
