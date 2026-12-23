"""LLM judge with the two metrics from the WixQA paper, plus a check of every claim against its sources.

The prompts are written from the paper's description of the metrics. They are not the paper's own prompts,
and the paper does not say how its ratings become a number from 0 to 1. We use (rating - 1) / 4.
"""

from typing import Literal

from pydantic import BaseModel

from support_rag.answering import format_sources

FACTUALITY_INSTRUCTIONS = """You grade a customer support answer against a reference answer written by an expert.

Judge only whether the facts the customer needs from the reference are present and correct in the answer. Wording, \
length, tone and source numbers do not matter. Extra information only counts against the answer if it is wrong or \
would keep the customer from solving the problem.

5: every essential fact is there and nothing contradicts the reference
4: the customer can solve the problem, but a minor detail is missing
3: partly right, but an important detail is missing
2: only a small part matches
1: wrong, misleading or about something else

First give a justification of at most two sentences, then the rating."""

CONTEXT_RECALL_INSTRUCTIONS = """You grade whether retrieved help articles contain the information in a reference answer.

Split the reference answer into the pieces of information it consists of, and check whether each piece is stated in \
the articles. Ignore everything else in the articles. Do not use your own knowledge.

5: every piece is in the articles
4: all but a minor piece
3: about half, or an important piece is missing
2: only a small part
1: nothing relevant

First give a justification of at most two sentences, then the rating."""

GROUNDEDNESS_INSTRUCTIONS = """You check whether a customer support answer is supported by the articles it cites.

Split the answer into its separate factual claims, including each step the customer is told to take. For each claim, \
set supported to true only if the articles state it or it follows directly from them. Do not use your own knowledge. \
Leave out greetings and source numbers."""


class Rating(BaseModel):
    justification: str
    rating: Literal[1, 2, 3, 4, 5]


class Claim(BaseModel):
    claim: str
    supported: bool


class Claims(BaseModel):
    claims: list[Claim]


def rating_to_score(rating):
    return (rating - 1) / 4


def judge_factuality(question, reference_answer, answer_text, llm):
    prompt = (
        f"<question>\n{question}\n</question>\n\n<reference>\n{reference_answer}\n</reference>\n\n"
        f"<answer>\n{answer_text}\n</answer>"
    )
    result = llm.ask(FACTUALITY_INSTRUCTIONS, prompt, Rating)
    return rating_to_score(result.output.rating), result


def judge_context_recall(question, reference_answer, articles, llm):
    prompt = (
        f"{format_sources(articles)}\n\n<question>\n{question}\n</question>\n\n"
        f"<reference>\n{reference_answer}\n</reference>"
    )
    result = llm.ask(CONTEXT_RECALL_INSTRUCTIONS, prompt, Rating)
    return rating_to_score(result.output.rating), result


def judge_groundedness(answer_text, cited_articles, llm):
    """Share of claims that the cited articles support."""
    prompt = f"{format_sources(cited_articles)}\n\n<answer>\n{answer_text}\n</answer>"
    result = llm.ask(GROUNDEDNESS_INSTRUCTIONS, prompt, Claims)
    claims = result.output.claims
    if not claims:
        return None, result
    return sum(claim.supported for claim in claims) / len(claims), result
