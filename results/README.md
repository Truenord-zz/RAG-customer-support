# Results so far

All numbers are from the 200 **development** questions (`wixqa_simulated`), measured on 23 and 24 December 2026.
The final test on `wixqa_expertwritten` has not been run.

## Current version

Fine-tuned small re-ranker, 10 articles, titles in every chunk and clearer rules for when to decline.
Claude Haiku 5.5 answers and judges.

| | BM25 | Hybrid + large re-ranker | Hybrid + fine-tuned small re-ranker |
|---|---|---|---|
| Factuality, declined counts as 0 | 0.530 | 0.608 | **0.605** |
| Context Recall | 0.615 | 0.729 | **0.706** |
| Claims supported by the cited articles | 0.954 | 0.961 | 0.960 |
| Declined | 17.0% | 11.0% | 11.5% |
| Median / p95 | 1.9 / 6.0 s | 2.2 / 6.2 s | 1.9 / 5.9 s |

The current version gains 7.5 points in Factuality over BM25 (95% interval 2.8 to 12.2) and 9.1 in Context Recall
(5.5 to 13.0). Against the large re-ranker, Factuality is the same (-0.2 points, -3.2 to 2.8), and Context Recall is
2.2 points lower (-4.4 to -0.2).
The WixQA paper used 5 documents, so these Context Recall numbers cannot be compared directly with the paper.

The sections below show how we got here, starting with the first version.

## Can the judge be trusted?

A person rated 30 answers from 1 to 5 against the reference answer, without seeing the judge's rating. The answers were
picked to cover all five ratings, so they are not a random sample.

| | All 30 | Without 2 bad reference answers |
|---|---|---|
| Same rating | 12 | 11 of 28 |
| At most one apart | 24 | 22 of 28 |
| Agree on whether the answer is good (4-5) | 24 | 22 of 28 |

When they disagreed, Haiku was usually the stricter one (14 against 4), so there is no sign that it is lenient with its
own answers. This says nothing about GPT-4o. The check of answers without the correct articles is not finished.

## Fine-tuning the small re-ranker

`scripts/train_reranker.py` trains `cross-encoder/ms-marco-MiniLM-L6-v2` on the synthetic WixQA questions: the correct
article against 7 random wrong ones from the 20 candidates. Training questions that nearly repeat a development or final-test
question were removed. That left 5,531 for training and 618 for picking the best of three epochs.

| 20 candidates | Recall@5 | nDCG@10 | Re-ranking, median |
|---|---|---|---|
| Small | 0.624 | 0.498 | 27 ms |
| **Small, fine-tuned** | **0.642** | **0.551** | **27 ms** |
| Large | 0.654 | 0.554 | 291 ms |

The rule was set before training: switch if the small model loses at most 2 points in Recall@5. It loses 1.2, but the
95% interval goes from -5.8 to 3.3, so the real loss can be larger. Fine-tuning gives +5.3 points in nDCG@10 (2.3 to 8.3).
Its gain in Recall@5 is not certain (-2.5 to 6.2). The synthetic questions are easy, since the untrained model already
reaches 0.981 in Recall@5 on them, so there is a limit to what they can teach.

![Speed against quality](speed_quality.svg)

`reranking_development.csv` has the current numbers for 20, 50 and 100 candidates.

## BM25 + RM3

RM3 adds typical words from the best articles to the question and searches again. With an original-question weight of 1
it gives exactly the same scores as BM25, as it should.

| | Recall@5 | nDCG@10 |
|---|---|---|
| BM25 | 0.392 | 0.346 |
| BM25 + RM3, usual settings | 0.418 (-2.2 to +7.8 points) | 0.333 (-4.2 to +1.5 points) |

None of the 18 settings gave a certain gain over BM25, alone or together with E5, so BM25 was kept. RM3 loses 6.6 points in
nDCG@10 on the questions where BM25 already had a correct article in the top 5, and gains 2.8 on the others.

## Search, first version

| Method | Recall@5 | nDCG@10 | Median time |
|---|---|---|---|
| BM25 | 0.392 | 0.346 | 0.3 ms |
| E5 | 0.557 | 0.467 | 27 ms |
| Hybrid | 0.578 | 0.506 | 28 ms |
| **Hybrid + large re-ranker, 20 candidates** | **0.648** | 0.525 | 33 + 290 ms |

## Re-ranking, first version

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

## Answers, first version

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

## Why answers failed in the first version

72 of the 200 questions were declined or got a Factuality below 0.5. They are sorted by rule: Context Recall below 0.5
means that the search did not find enough.

| Cause | Questions |
|---|---|
| The search did not find enough | 39, of which 25 were rightly declined |
| Declined, although the articles held at least half of the answer | 21 |
| Poor answer, although the articles held at least half of the answer | 12 |

## Changes after the error analysis

The tables above are from the first version (commit 5e79b07). Three changes were then measured on the same questions:

1. Every chunk starts with the article title, not only the first. E5 alone: Recall@5 0.557 to 0.592. After re-ranking:
   0.648 to 0.654, which is too small to be certain (95% interval for the difference -0.027 to 0.038). nDCG@10: 0.525
   to 0.554.
2. The model is told that "this is not possible" is an answer, and to answer what the articles cover.
3. The model gets 10 articles instead of 5.

| | First version | Changes 1 and 2 | Changes 1, 2 and 3 |
|---|---|---|---|
| Factuality, declined counts as 0 | 0.533 | 0.578 | **0.608** |
| Context Recall | 0.664 | 0.699 | 0.729 |
| Claims supported by the cited articles | 0.950 | 0.952 | 0.961 |
| Declined | 23.0% | 14.5% | 11.0% |
| Median / p95 | 2.7 / 5.4 s | 2.1 / 6.1 s | 2.2 / 6.2 s |

Factuality against the first version: +4.5 points (95% interval 1.1 to 8.1) with changes 1 and 2, and +7.5 points
(4.0 to 11.1) with all three. Going from 5 to 10 articles gives +3.0 points on its own (-0.3 to 6.4), which is not certain.

With the correct articles removed:

| | First version | Changes 1 and 2 | Changes 1, 2 and 3 |
|---|---|---|---|
| Declined | 34.0% | 23.5% | 22.0% |
| Good answer from other articles | 32.0% | 31.5% | 40.0% |
| Partly right | 15.5% | 19.0% | 17.5% |
| Poor answer | 18.5% | 26.0% | 20.5% |

The changes were chosen on these questions, so the final test may show a smaller gain.

## Files

- `rm3_development.csv`: all RM3 settings
- `search_development.csv` and `reranking_development.csv`: the search tables
- `answers_development_*.jsonl`: every question, answer, source and score. Files with
  `tuned` are the current version, `reranked` use the large re-ranker, and `5_sources` have changes 1 and 2 only
- `human_ratings.json`: the ratings by hand, compared by `scripts/compare_judge.py`
- `review_items.json`: 50 answers from the first version, picked for a check by hand
