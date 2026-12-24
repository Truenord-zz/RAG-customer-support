import argparse
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from support_rag.answering import NUMBER_OF_SOURCES, answer_question
from support_rag.data import load_articles, load_questions
from support_rag.judging import judge_context_recall, judge_factuality, judge_groundedness
from support_rag.keyword_search import KeywordSearch
from support_rag.llm import CLAUDE_MODEL, GPT_MODEL, CachedLLM, LLMError

# Scores from two judges cannot be compared, so each data split has exactly one.
JUDGE_BY_SPLIT = {"development": CLAUDE_MODEL, "final-test": GPT_MODEL}
SIMULTANEOUS_QUESTIONS = {CLAUDE_MODEL: 8, GPT_MODEL: 4}


def build_search_method(name, articles):
    keyword_search = KeywordSearch(articles)
    if name == "bm25":
        return keyword_search

    from support_rag.reranking import LARGE_MODEL_NAME, TUNED_MODEL_PATH, RerankedSearch, load_reranker
    from support_rag.semantic_search import SemanticSearch

    model_name = TUNED_MODEL_PATH if name == "tuned" else LARGE_MODEL_NAME
    return RerankedSearch(
        keyword_search, SemanticSearch(articles), load_reranker(model_name), number_of_candidates=20
    )


def retrieve(search_method, question, article_by_id, remove_correct_articles, number_of_sources):
    start_time = time.perf_counter()
    ranking = search_method.search(question["question"])
    search_seconds = time.perf_counter() - start_time

    if remove_correct_articles:
        ranking = [article_id for article_id in ranking if article_id not in question["article_ids"]]
    return [article_by_id[article_id] for article_id in ranking[:number_of_sources]], search_seconds


def answer_and_judge(question, articles, search_seconds, answer_llm, judge_llm):
    row = {
        "question": question["question"],
        "reference_answer": question["answer"],
        "correct_article_ids": question["article_ids"],
    }
    try:
        answer, result = answer_question(question["question"], articles, answer_llm)
        row.update(
            answer=answer.text,
            declined=answer.declined,
            decline_reason=answer.decline_reason,
            invalid_sources=answer.has_invalid_sources,
            cited_article_ids=answer.cited_article_ids,
            retrieved_article_ids=[article["id"] for article in articles],
            search_seconds=search_seconds,
            total_seconds=search_seconds + result.seconds,
            answer_cost=result.cost_in_usd,
            judge_cost=0.0,
        )

        row["judge"] = judge_llm.model
        row["context_recall"], result = judge_context_recall(
            question["question"], question["answer"], articles, judge_llm
        )
        row["context_recall_reason"] = result.output.justification
        row["judge_cost"] += result.cost_in_usd
        if not answer.declined:
            row["factuality"], result = judge_factuality(
                question["question"], question["answer"], answer.text, judge_llm
            )
            row["factuality_reason"] = result.output.justification
            row["judge_cost"] += result.cost_in_usd
            cited_articles = [article for article in articles if article["id"] in answer.cited_article_ids]
            row["groundedness"], result = judge_groundedness(answer.text, cited_articles, judge_llm)
            row["unsupported_claims"] = [claim.claim for claim in result.output.claims if not claim.supported]
            row["judge_cost"] += result.cost_in_usd
    except LLMError as error:
        row["error"] = str(error)
    return row


def summarize(rows):
    table = pd.DataFrame(rows)
    failed = table["error"].notna().sum() if "error" in table else 0
    if failed:
        table = table[table["error"].isna()]
    summary = {"questions": len(table), "failed": int(failed)}
    if table.empty:
        return summary

    summary["declined"] = table["declined"].astype(float).mean()
    summary["invalid sources"] = table["invalid_sources"].astype(float).mean()
    if "context_recall" in table:
        summary["context recall"] = table["context_recall"].mean()
    if "factuality" in table:
        summary["factuality, answered"] = table["factuality"].mean()
        summary["factuality, declined as 0"] = table["factuality"].fillna(0).mean()
        summary["groundedness"] = table["groundedness"].mean()
        # Other articles can hold the answer too, so answering without the correct ones is not always a mistake.
        summary["answered with factuality below 0.5"] = (table["factuality"] < 0.5).mean()
    summary["median seconds"] = table["total_seconds"].median()
    summary["p95 seconds"] = table["total_seconds"].quantile(0.95)
    summary["answer cost USD"] = table["answer_cost"].sum()
    summary["judge cost USD"] = table["judge_cost"].sum()
    return summary


def run(
    questions,
    search_method,
    article_by_id,
    answer_llm,
    judge_llm,
    remove_correct_articles,
    number_of_sources=NUMBER_OF_SOURCES,
):
    # Search one question at a time, so the GPU timings are not disturbed.
    search_method.search(questions[0]["question"])  # warm up before timing
    retrieved = [
        retrieve(search_method, question, article_by_id, remove_correct_articles, number_of_sources)
        for question in questions
    ]

    def process(question_and_sources):
        question, (articles, search_seconds) = question_and_sources
        return answer_and_judge(question, articles, search_seconds, answer_llm, judge_llm)

    with ThreadPoolExecutor(SIMULTANEOUS_QUESTIONS[judge_llm.model]) as executor:
        return list(executor.map(process, zip(questions, retrieved)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--search", choices=["bm25", "reranked", "tuned"], default="tuned")
    parser.add_argument("--split", choices=list(JUDGE_BY_SPLIT), default="development")
    parser.add_argument("--questions", type=int, help="use a fixed random sample instead of all questions")
    parser.add_argument("--remove-correct-articles", action="store_true")
    parser.add_argument("--sources", type=int, default=NUMBER_OF_SOURCES, help="articles given to the model")
    arguments = parser.parse_args()

    articles = load_articles()
    article_by_id = {article["id"]: article for article in articles}
    questions = load_questions(arguments.split)
    if arguments.questions:
        questions = random.Random(0).sample(questions, arguments.questions)

    judge_model = JUDGE_BY_SPLIT[arguments.split]
    rows = run(
        questions,
        build_search_method(arguments.search, articles),
        article_by_id,
        answer_llm=CachedLLM(CLAUDE_MODEL),
        judge_llm=CachedLLM(judge_model),
        remove_correct_articles=arguments.remove_correct_articles,
        number_of_sources=arguments.sources,
    )

    summary = summarize(rows)
    print(f"\n{arguments.split}, {arguments.search}, judge: {judge_model}")
    print(pd.Series(summary).round(4).to_string())

    name_parts = ["answers", arguments.split, arguments.search]
    if arguments.remove_correct_articles:
        name_parts.append("without_correct_articles")
    if arguments.sources != NUMBER_OF_SOURCES:
        name_parts.append(f"{arguments.sources}_sources")
    if arguments.questions:
        name_parts.append(f"sample{arguments.questions}")
    results_path = Path("results") / ("_".join(name_parts) + ".jsonl")
    results_path.parent.mkdir(exist_ok=True)
    results_path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    print(f"Saved every answer in {results_path}")
