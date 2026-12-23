# Results so far

All numbers are from the 200 **development** questions (`wixqa_simulated`), measured on 23 December 2026.
The final test on `wixqa_expertwritten` has not been run.

## Search

| Method | Recall@5 | nDCG@10 | Median time |
|---|---|---|---|
| BM25 | 0.392 | 0.346 | 0.3 ms |
| E5 | 0.557 | 0.467 | 27 ms |
| Hybrid | 0.578 | 0.506 | 28 ms |
| **Hybrid + large re-ranker, 20 candidates** | **0.648** | 0.525 | 33 + 290 ms |

## Re-ranking: speed against quality

| Model | Candidates | Recall@5 | nDCG@10 | Re-ranking, median | p95 |
|---|---|---|---|---|---|
| Large | 100 | 0.637 | 0.540 | 1,237 ms | 1,376 ms |
| Large | 50 | 0.642 | 0.538 | 659 ms | 747 ms |
| **Large** | **20** | **0.648** | 0.525 | **290 ms** | 309 ms |
| Small | 100 | 0.576 | 0.468 | 98 ms | 109 ms |
| Small | 50 | 0.581 | 0.470 | 55 ms | 60 ms |
| Small | 20 | 0.593 | 0.468 | 28 ms | 29 ms |

Large is `BAAI/bge-reranker-v2-m3` and small is `cross-encoder/ms-marco-MiniLM-L6-v2`, in half precision on an
RTX 2060 SUPER. With 20 candidates the large model gains 7.0 points over hybrid search (95% interval 1.5 to 12.8).
The differences between 20, 50 and 100 candidates are too small to be certain, so 20 was chosen for speed.

## Answers

Claude Haiku 5.5 answers from five articles. Claude Haiku 5.5 is also the judge here, so it grades its own answers.
Use these numbers to compare the two systems, not as absolute quality, and never against numbers judged by GPT-4o.

| | BM25 | Hybrid + re-ranker |
|---|---|---|
| Factuality, declined counts as 0 | 0.428 | **0.533** |
| Factuality, answered questions only | 0.624 | 0.692 |
| Context Recall | 0.531 | **0.664** |
| Share of claims supported by the cited articles | 0.956 | 0.950 |
| Declined | 31.5% | 23.0% |
| Median time from question to answer | 2.0 s | 2.7 s |
| p95 | 5.0 s | 5.4 s |

The gain in Factuality is 10.5 points (95% interval 5.5 to 15.8).

## When the correct articles are removed

| Outcome | Share |
|---|---|
| Declined | 34.0% |
| Good answer from other articles (Factuality 0.75 or 1) | 32.0% |
| Partly right (0.5) | 15.5% |
| Poor answer (below 0.5) | 18.5% |

The goal was to decline at least 80%. Many articles overlap, so many questions can still be answered.

## Why answers fail

72 of the 200 questions were declined or got a Factuality below 0.5. They are sorted by rule: Context Recall below 0.5
means that the search did not find enough.

| Cause | Questions |
|---|---|
| The search did not find enough | 39, of which 25 were rightly declined |
| Declined, although the articles held at least half of the answer | 21 |
| Poor answer, although the articles held at least half of the answer | 12 |

## Files

- `search_development.csv` and `reranking_development.csv`: the search tables
- `answers_development_*.jsonl`: every question, answer, source and score
- `review_items.json`: 50 answers picked for a check by hand
