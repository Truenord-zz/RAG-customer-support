"""Fine-tune the small re-ranker on the synthetic WixQA questions. The best epoch is picked on 10 % held-out questions."""

import json
import os
import random
from pathlib import Path

# Train with plain PyTorch layers instead of downloading kernels. Must be set before transformers is imported.
os.environ["USE_HUB_KERNELS"] = "NO"

import torch
from sentence_transformers import CrossEncoder

from support_rag.data import (
    load_articles,
    load_development_questions,
    load_final_test_questions,
    load_synthetic_questions,
)
from support_rag.evaluation import ndcg_at_k, recall_at_k
from support_rag.keyword_search import KeywordSearch
from support_rag.reranking import SMALL_MODEL_NAME, TUNED_MODEL_PATH, RerankedSearch
from support_rag.semantic_search import SemanticSearch

CANDIDATES_PATH = Path("cache/training_candidates.json")
NUMBER_OF_CANDIDATES = 20
NEGATIVES_PER_QUESTION = 7
QUESTIONS_PER_BATCH = 16
EPOCHS = 3
LEARNING_RATE = 2e-5
MAX_WORD_OVERLAP = 0.6


def words(text):
    return set("".join(character if character.isalnum() else " " for character in text.lower()).split())


def word_overlap(first_words, second_words):
    return len(first_words & second_words) / max(len(first_words | second_words), 1)


def remove_similar_questions(questions, evaluation_questions):
    """Drop training questions that nearly repeat a question we measure on."""
    evaluation_words = [words(question["question"]) for question in evaluation_questions]
    return [
        question for question in questions
        if max(word_overlap(words(question["question"]), other) for other in evaluation_words) < MAX_WORD_OVERLAP
    ]


def find_training_candidates():
    if CANDIDATES_PATH.exists():
        return json.loads(CANDIDATES_PATH.read_text(encoding="utf-8"))

    questions = remove_similar_questions(
        load_synthetic_questions(), load_development_questions() + load_final_test_questions()
    )
    articles = load_articles()
    search_method = RerankedSearch(KeywordSearch(articles), SemanticSearch(articles), None, NUMBER_OF_CANDIDATES)
    examples = [
        {
            "question": question["question"],
            "correct_article_ids": question["article_ids"],
            "candidates": search_method.find_candidates(question["question"]),
        }
        for question in questions
    ]
    CANDIDATES_PATH.write_text(json.dumps(examples), encoding="utf-8")
    return examples


def validate(model, examples):
    recall_scores, ndcg_scores = [], []
    pairs = [(example["question"], text) for example in examples for _, text in example["candidates"]]
    scores = iter(model.predict(pairs, batch_size=128, show_progress_bar=False))
    for example in examples:
        scored = [(next(scores), article_id) for article_id, _ in example["candidates"]]
        ranking = [article_id for _, article_id in sorted(scored, key=lambda pair: -pair[0])]
        recall_scores.append(recall_at_k(ranking, example["correct_article_ids"], k=5))
        ndcg_scores.append(ndcg_at_k(ranking, example["correct_article_ids"], k=10))
    return sum(recall_scores) / len(examples), sum(ndcg_scores) / len(examples)


def make_batch(examples, randomizer):
    """The correct article comes first for every question, followed by random wrong candidates."""
    pairs = []
    for example in examples:
        correct = [text for article_id, text in example["candidates"] if article_id in example["correct_article_ids"]]
        wrong = [text for article_id, text in example["candidates"] if article_id not in example["correct_article_ids"]]
        texts = correct[:1] + randomizer.sample(wrong, NEGATIVES_PER_QUESTION)
        pairs += [(example["question"], text) for text in texts]
    return pairs


def train(model, training_examples, validation_examples):
    randomizer = random.Random(0)
    torch.manual_seed(0)
    optimizer = torch.optim.AdamW(model.model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    number_of_steps = EPOCHS * (len(training_examples) // QUESTIONS_PER_BATCH)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, LEARNING_RATE, total_steps=number_of_steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(model.device.type)

    recall, best_ndcg = validate(model, validation_examples)
    print(f"before training: validation Recall@5 = {recall:.3f}, nDCG@10 = {best_ndcg:.3f}", flush=True)
    for epoch in range(1, EPOCHS + 1):
        randomizer.shuffle(training_examples)
        model.model.train()
        total_loss = 0.0
        for step in range(len(training_examples) // QUESTIONS_PER_BATCH):
            batch = training_examples[step * QUESTIONS_PER_BATCH:(step + 1) * QUESTIONS_PER_BATCH]
            encoded = model.tokenizer(
                *zip(*make_batch(batch, randomizer)), padding=True, truncation=True, max_length=512, return_tensors="pt"
            ).to(model.device)
            with torch.autocast(model.device.type, dtype=torch.float16):
                scores = model.model(**encoded).logits.view(len(batch), -1)
            correct_positions = torch.zeros(len(batch), dtype=torch.long, device=scores.device)
            loss = torch.nn.functional.cross_entropy(scores.float(), correct_positions)

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            total_loss += loss.item()

        model.model.eval()
        recall, ndcg = validate(model, validation_examples)
        print(
            f"epoch {epoch}: loss = {total_loss / (step + 1):.3f}, "
            f"validation Recall@5 = {recall:.3f}, nDCG@10 = {ndcg:.3f}",
            flush=True,
        )
        if ndcg > best_ndcg:
            best_ndcg = ndcg
            model.save_pretrained(TUNED_MODEL_PATH)


if __name__ == "__main__":
    examples = find_training_candidates()
    random.Random(0).shuffle(examples)
    number_of_validation_examples = len(examples) // 10
    validation_examples = examples[:number_of_validation_examples]
    # The loss needs the correct article among the candidates.
    training_examples = [
        example for example in examples[number_of_validation_examples:]
        if any(article_id in example["correct_article_ids"] for article_id, _ in example["candidates"])
    ]
    print(f"{len(training_examples)} training and {len(validation_examples)} validation questions", flush=True)

    model = CrossEncoder(SMALL_MODEL_NAME, max_length=512, activation_fn=torch.nn.Identity())
    train(model, training_examples, validation_examples)
