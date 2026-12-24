"""Fine-tune the E5 search model on the synthetic WixQA questions. The development questions are not used here."""

import os
import random
import time

# Train with plain PyTorch layers instead of downloading kernels. Must be set before transformers is imported.
os.environ["USE_HUB_KERNELS"] = "NO"

import torch
from sentence_transformers import SentenceTransformer

from scripts.train_reranker import find_training_candidates
from support_rag.chunking import split_into_chunks
from support_rag.data import load_articles
from support_rag.evaluation import ndcg_at_k, recall_at_k
from support_rag.semantic_search import MODEL_NAME, TUNED_MODEL_PATH

QUESTIONS_PER_BATCH = 16
EPOCHS = 2
LEARNING_RATE = 1e-5
TEMPERATURE = 0.02
FROZEN_LAYERS = 12  # The lower half of the model stays as it is, so the training fits on an 8 GB card.


def validate(model, chunks, examples):
    """Search all articles for every validation question."""
    model.eval()
    with torch.autocast(model.device.type, dtype=torch.float16):
        passages = model.encode(
            ["passage: " + chunk["text"] for chunk in chunks],
            batch_size=64, normalize_embeddings=True, convert_to_tensor=True, show_progress_bar=False,
        ).float()
        questions = model.encode(
            ["query: " + example["question"] for example in examples],
            batch_size=64, normalize_embeddings=True, convert_to_tensor=True, show_progress_bar=False,
        ).float()
    recall_scores, ndcg_scores = [], []
    for scores, example in zip(questions @ passages.T, examples):
        best_chunks = scores.topk(100).indices.tolist()
        ranking = list(dict.fromkeys(chunks[position]["article_id"] for position in best_chunks))
        recall_scores.append(recall_at_k(ranking, example["correct_article_ids"], k=5))
        ndcg_scores.append(ndcg_at_k(ranking, example["correct_article_ids"], k=10))
    return sum(recall_scores) / len(examples), sum(ndcg_scores) / len(examples)


def make_batch(examples, randomizer):
    """One correct chunk per question, then one wrong candidate per question."""
    correct, wrong = [], []
    for example in examples:
        correct_ids = example["correct_article_ids"]
        correct.append(next(text for article_id, text in example["candidates"] if article_id in correct_ids))
        wrong.append(randomizer.choice([text for article_id, text in example["candidates"] if article_id not in correct_ids]))
    questions = ["query: " + example["question"] for example in examples]
    return questions, ["passage: " + text for text in correct + wrong]


def embed(model, texts):
    features = {name: value.to(model.device) for name, value in model.tokenize(texts).items() if torch.is_tensor(value)}
    return torch.nn.functional.normalize(model(features)["sentence_embedding"].float(), dim=-1)


def train(model, chunks, training_examples, validation_examples):
    randomizer = random.Random(0)
    torch.manual_seed(0)
    transformer = model[0].auto_model
    transformer.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for part in [transformer.embeddings, *transformer.encoder.layer[:FROZEN_LAYERS]]:
        part.requires_grad_(False)

    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=LEARNING_RATE, weight_decay=0.01)
    steps_per_epoch = len(training_examples) // QUESTIONS_PER_BATCH
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, LEARNING_RATE, total_steps=EPOCHS * steps_per_epoch, pct_start=0.1
    )
    scaler = torch.amp.GradScaler(model.device.type)

    recall, best_ndcg = validate(model, chunks, validation_examples)
    print(f"before training: validation Recall@5 = {recall:.3f}, nDCG@10 = {best_ndcg:.3f}", flush=True)
    for epoch in range(1, EPOCHS + 1):
        randomizer.shuffle(training_examples)
        model.train()
        total_loss, start_time = 0.0, time.time()
        for step in range(steps_per_epoch):
            batch = training_examples[step * QUESTIONS_PER_BATCH:(step + 1) * QUESTIONS_PER_BATCH]
            questions, passages = make_batch(batch, randomizer)
            with torch.autocast(model.device.type, dtype=torch.float16):
                question_embeddings, passage_embeddings = embed(model, questions), embed(model, passages)
            # Every question must prefer its own chunk over all the other chunks in the batch.
            scores = question_embeddings @ passage_embeddings.T / TEMPERATURE
            loss = torch.nn.functional.cross_entropy(scores, torch.arange(len(batch), device=scores.device))

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            total_loss += loss.item()
            if step % 50 == 0:
                print(f"step {step} of {steps_per_epoch}, {time.time() - start_time:.0f} s", flush=True)

        recall, ndcg = validate(model, chunks, validation_examples)
        print(
            f"epoch {epoch}: loss = {total_loss / steps_per_epoch:.3f}, "
            f"validation Recall@5 = {recall:.3f}, nDCG@10 = {ndcg:.3f}",
            flush=True,
        )
        if ndcg > best_ndcg:
            best_ndcg = ndcg
            model.save_pretrained(TUNED_MODEL_PATH)


if __name__ == "__main__":
    examples = find_training_candidates()
    random.Random(0).shuffle(examples)  # the same split as for the re-ranker
    number_of_validation_examples = len(examples) // 10
    training_examples = [
        example for example in examples[number_of_validation_examples:]
        if any(article_id in example["correct_article_ids"] for article_id, _ in example["candidates"])
    ]
    model = SentenceTransformer(MODEL_NAME)
    chunks = split_into_chunks(load_articles(), model.tokenizer)
    train(model, chunks, training_examples, examples[:number_of_validation_examples])
