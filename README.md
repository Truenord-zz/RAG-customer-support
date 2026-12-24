# Customer support RAG

Answers customer support questions from a knowledge base of 6,221 help articles and cites its sources.
It declines when the articles do not hold the answer.

![The demo page with an answer and its sources](docs/demo.jpg)

Data: [WixQA](https://huggingface.co/datasets/Wix/WixQA) by Wix.com AI Research (MIT).

## Results

**Final test:** not run yet. It uses the 200 expert-written questions once, after everything is locked, with GPT-4o as judge.

The numbers below are from the 200 development questions, which were also used to choose the settings.
Claude Haiku 5.5 is both the answering model and the judge here.

| | BM25 | Hybrid + fine-tuned re-ranker |
|---|---|---|
| Factuality, declined counts as 0 | 0.530 | **0.605** |
| Context Recall | 0.615 | **0.706** |
| Claims supported by the cited articles | 0.954 | 0.960 |
| Declined | 17.0% | 11.5% |
| Median / p95 | 1.9 / 6.0 s | 1.9 / 5.9 s |

The gain in Factuality is 7.5 points (95% interval 2.8 to 12.2).

![Speed against quality for the re-rankers](results/speed_quality.svg)

The small re-ranker was fine-tuned on 5,531 synthetic questions. It loses 1.2 points in Recall@5 against a model that
takes 10 times as long (95% interval -5.8 to 3.3), and Factuality is the same.

All experiments, including the ones that did not help, are in [results/README.md](results/README.md).

## How it works

1. **Search:** BM25 and E5 embeddings each rank the articles, and the two lists are combined with reciprocal rank fusion.
2. **Re-ranking:** a fine-tuned MiniLM cross-encoder reads the best chunk of 20 candidates and reorders them.
3. **Answer:** Claude Haiku 5.5 gets the 10 best articles and must cite them or decline. An answer that cites an unknown
   source, or none, is rejected.

## Remaining errors

48 of the 200 development answers were declined or got a Factuality below 0.5.

- **The search does not find enough (30, of which 16 were declined).** For "how can I switch from AI-generated site to
  custom" it finds nothing about copying the content to a new site.
- **Wrong answer from good articles (11).** A student council without a company is told that it cannot use Wix Payments,
  although it can sign up as an individual.
- **Declined, although the articles hold at least half of the answer (7).** One customer bought a plan for the wrong
  "domain" but meant the wrong site, and the assistant did not make that connection.

Some reference answers are also wrong: one question about leaving Wix has an answer about refunds.

When the correct articles are removed, the assistant declines only 23% of the questions. The goal was 80%. 36% still get
a good answer from other articles, but 21% get a poor one.

## Run

```
pip install -r requirements.txt
python -m scripts.train_reranker
```

The training takes about 40 minutes on an RTX 2060 SUPER, including the first E5 embeddings. The model is saved in
`cache/tuned_reranker`.

For the demo, copy `.env.example` to `.env`, fill in `ANTHROPIC_API_KEY` and start the server:

```
python -m uvicorn support_rag.api:app
```

Open http://127.0.0.1:8000. `POST /ask` takes `{"question": "..."}` and returns the answer, its sources and the time for
each step.

To repeat the experiments:

```
python -m scripts.check_data
python -m scripts.compare_search --methods bm25 bm25_rm3 e5 hybrid
python -m scripts.compare_reranking
python -m scripts.draw_speed_chart
python -m scripts.evaluate_answers --search bm25
python -m scripts.evaluate_answers --search tuned
python -m scripts.evaluate_answers --search tuned --remove-correct-articles
python -m scripts.compare_judge
pytest
```

The answers cost about 0.80 USD per run on the development questions. `wixqa_expertwritten` is held out for the final test.
