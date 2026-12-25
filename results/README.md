# Results

This page is for readers who want the details. The short version is in the [main README](../README.md).

**Status:** the final test was run once, on 24 December 2026. The version that was tested has the git tag
`final-test-version`. In the tables, "current version" is that version with Claude Haiku
5.5. The demo has since switched to Claude Sonnet 5.6, see
[Answers from Claude Sonnet 5.6](#answers-from-claude-sonnet-56). All other numbers are from the 200 development questions.

## Words used here

| Word | Meaning |
|---|---|
| Development questions | 200 questions used to try things out and choose settings (`wixqa_simulated`) |
| Final test | 200 other questions from real customers, with answers written by experts. Used once at the end (`wixqa_expertwritten`) |
| BM25 | Search that matches words. This is the simple version that everything is compared with |
| E5 | Search that matches meaning |
| Hybrid | BM25 and E5 combined |
| Re-ranker | The model that sorts the articles that the search found |
| Recall@5 | How many of the correct articles are among the first 5. 1 is best |
| nDCG@10 | Like recall, but the correct articles must also be near the top. 1 is best |
| Factuality | How well the answer matches the reference answer, from 0 to 1. A declined question counts as 0 |
| Context Recall | How much of the reference answer can be found in the articles that the model was given, from 0 to 1 |
| Supported claims | The share of statements in the answers that the cited articles back up |
| 95% interval | The range where the true difference probably lies. If it includes 0, the difference may be chance |
| p95 | 95% of the answers were faster than this |

Factuality and Context Recall come from the WixQA paper. A language model gives the grades. The prompts are my own, and I
gave the model 10 articles where the paper used 5, so the numbers cannot be compared directly with the paper.

## Final test

200 real customer questions with answers written by experts, graded by GPT-4o. No question failed.

| | BM25 | Current version | Difference | 95% interval |
|---|---|---|---|---|
| Factuality | 0.710 | **0.820** | 0.110 | 0.061 to 0.160 |
| Context Recall | 0.700 | **0.808** | 0.108 | 0.068 to 0.150 |
| Supported claims | 0.981 | 0.976 | | |
| Declined | 10.0% | 5.5% | | |
| Median / p95 time | 2.0 / 6.2 s | 2.0 / 6.1 s | | |

So the answer to the main question is yes. The current version got a higher Factuality on 51 questions, a lower one on 22 and
the same on 127. The scores are higher than on the development questions, but both the questions and the grader are different,
so that is not an improvement.

**With the correct articles hidden** it declined 11.0%, far from the goal of 80%. 56.5% of the answers were still good, 22.5%
partly right and 10.0% poor.

**The 18 questions that were declined or got a Factuality below 0.5:**

| Cause | Questions |
|---|---|
| Declined, although the articles held at least half of the answer | 8 |
| Poor answer, although the articles held at least half of the answer | 5 |
| The search did not find enough, and the assistant declined | 3 |
| The search did not find enough, and the assistant gave a poor answer | 2 |

**The search methods:**

| Method | Recall@5 | nDCG@10 |
|---|---|---|
| BM25 | 0.482 | 0.418 |
| BM25 + RM3 | 0.485 | 0.404 |
| E5 | 0.649 | 0.548 |
| Hybrid | 0.623 | 0.549 |
| Hybrid + small re-ranker | 0.612 | 0.527 |
| Hybrid + trained small re-ranker (current version) | 0.636 | 0.540 |
| Hybrid + large re-ranker | 0.668 | 0.579 |

Most of the gain over BM25 comes from the search that matches meaning. The trained re-ranker is not clearly better than no
re-ranker: the difference in Recall@5 is 0.012 (-0.039 to 0.065), and it was
0.039 (-0.012 to 0.091) on the development questions. The large one is 0.045 better than no re-ranker, which may
also be chance (-0.010 to 0.102). I did not test the answers without a re-ranker here, and I have not changed the version
after seeing these numbers.

### Check with a newer grader

GPT-4o is an older model. On 25 December 2026, after the final test, GPT-6.2 Sol graded the same saved answers with the same
instructions. This was not part of the plan below, and nothing else was changed or run again.

| | BM25 | Current version | Difference | 95% interval |
|---|---|---|---|---|
| Factuality, GPT-4o | 0.710 | 0.820 | 0.110 | 0.061 to 0.160 |
| Factuality, GPT-6.2 Sol | 0.565 | 0.651 | 0.086 | 0.049 to 0.126 |
| Good answers, GPT-4o | 133 | 160 | 27 | 14 to 40 |
| Good answers, GPT-6.2 Sol | 99 | 109 | 10 | -2 to 22 |
| Poor or declined, GPT-4o | 39 | 18 | -21 | -32 to -11 |
| Poor or declined, GPT-6.2 Sol | 52 | 22 | -30 | -41 to -20 |

Both graders give the current version a higher Factuality and far fewer poor or declined questions. They do not agree on the
good answers: with the newer grader, that difference may be chance. It often gave a 3 where GPT-4o gave a 4 or 5, because
the answer left out a detail from the reference.

On my 30 graded answers, the newer grader agreed with me on whether the answer was good in 24, against 22 for GPT-4o. In the
other 6 I called the answer good and it did not, so it is stricter than me.

### Answers from Claude Sonnet 5.6

On 25 December 2026, Sonnet 5.6 answered the same 200 questions from the same 10 articles that Haiku 5.5 had been given. The
search and the instructions were not changed. Both graders graded the answers. The demo now uses Sonnet.

| | BM25 + Haiku | Current search + Haiku | Current search + Sonnet |
|---|---|---|---|
| Good answers, GPT-6.2 Sol | 99 | 109 | **126** |
| Poor or declined, GPT-6.2 Sol | 52 | 22 | **15** |
| Factuality, GPT-6.2 Sol | 0.565 | 0.651 | **0.719** |
| Good answers, GPT-4o | 133 | 160 | **175** |
| Poor or declined, GPT-4o | 39 | 18 | **9** |
| Factuality, GPT-4o | 0.710 | 0.820 | **0.902** |
| Median time | 2.0 s | 2.0 s | 4.7 s |
| Cost per answer | 0.002 USD | 0.002 USD | 0.036 USD |

With the same articles, Sonnet gains 0.068 in Factuality with GPT-6.2 Sol (95% interval 0.041 to 0.094) and 0.082 with GPT-4o
(0.050 to 0.116). The test questions had already been used once, so this is a comparison and not a new final test. BM25 with
Sonnet, and Sonnet with the correct articles hidden, were not measured.

### The plan, written before the test

- **Main question:** does the current version get a higher Factuality than BM25? The answer is the difference with its 95%
  interval, calculated by `scripts/compare_answers.py`.
- **Also reported:** Context Recall, supported claims, declined questions, time, the result with the correct articles
  hidden, and Recall@5 and nDCG@10 for each search method.
- **Grader:** GPT-4o (`gpt-4o-2024-08-06`), so Claude does not grade its own answers. Its scores are never compared with the
  development scores, which Claude Haiku 5.5 gave.
- **Rules:** nothing is changed after the numbers are known. A call that fails for technical reasons is repeated. If it
  still fails, the question is left out for both versions, and the number is reported.
- **Known overlap:** one final-test question is worded much like a development question. Training questions that were
  worded much like a question from either set were removed.

## Current version on the development questions

| | BM25 | Hybrid + large re-ranker | Hybrid + trained small re-ranker |
|---|---|---|---|
| Factuality | 0.530 | 0.608 | **0.605** |
| Context Recall | 0.615 | 0.729 | **0.706** |
| Supported claims | 0.954 | 0.961 | 0.960 |
| Declined | 17.0% | 11.0% | 11.5% |
| Median / p95 time | 1.9 / 6.0 s | 2.2 / 6.2 s | 1.9 / 5.9 s |

Against BM25, the current version gains 0.075 in Factuality (95% interval 0.028 to 0.122) and 0.091 in Context Recall
(0.055 to 0.130). Against the large re-ranker, Factuality is the same (-0.032 to 0.028), and Context Recall is 0.022
lower (0.002 to 0.044 lower).

The 48 questions that were declined or got a Factuality below 0.5:

| Cause | Questions |
|---|---|
| The search did not find enough, and the assistant declined | 16 |
| The search did not find enough, and the assistant gave a poor answer | 14 |
| Poor answer, although the articles held at least half of the answer | 11 |
| Declined, although the articles held at least half of the answer | 7 |

## Can the automatic grader be trusted?

I graded 30 answers from 1 to 5 without seeing the grader's score. The answers were picked to cover all five grades, so they
are not a random sample.

| | Claude Haiku 5.5 (development) | GPT-4o (final test) |
|---|---|---|
| Same grade | 12 of 30 | 17 of 30 |
| At most one grade apart | 24 of 30 | 22 of 30 |
| Agree on whether the answer is good (4 or 5) | 24 of 30 | 22 of 30 |
| Grader stricter / more lenient than me | 14 / 4 | 7 / 6 |

Claude was usually stricter than me, so there is no sign that it is kind to its own answers. GPT-4o was about as often
stricter as more lenient. Both disagree with me on some answers, so a single grade can be wrong, and the averages say more.
Some reference answers are wrong too: one question about leaving Wix has an answer about refunds. Without the two bad
reference answers, the picture is the same (22 and 21 of 28 agree on whether the answer is good).

## What I tried

All numbers in this section are from the development questions.

### Training the small re-ranker: kept

The large re-ranker was good but slow. I trained a small one on 5,531 of the dataset's machine-written questions and used 618
others to pick the best of three rounds.

| 20 candidates | Recall@5 | nDCG@10 | Median time |
|---|---|---|---|
| Small | 0.624 | 0.498 | 27 ms |
| **Small, trained** | **0.642** | **0.551** | **27 ms** |
| Large | 0.654 | 0.554 | 291 ms |

Before training, I decided to switch if the small one lost at most 0.02 in Recall@5. It lost 0.012 and is about 10 times as
fast. The 95% interval goes from 0.058 lower to 0.033 higher, so the real loss can be larger. Training improved nDCG@10 for
certain (0.023 to 0.083), but maybe not Recall@5 (-0.025 to 0.062).

![Speed against quality for the re-rankers](speed_quality.svg)

### Adding words to the search (RM3): not kept

RM3 takes typical words from the best articles, adds them to the question and searches again.

| | Recall@5 | nDCG@10 |
|---|---|---|
| BM25 | 0.392 | 0.346 |
| BM25 + RM3 | 0.418 | 0.333 |

Both differences may be chance (-0.022 to 0.078, and -0.042 to 0.015). I tried 18 settings, alone and together with E5, and
none gave a certain gain.

### Three changes after reading the errors: kept

1. Every piece of an article starts with the article's title.
2. The model is told that "this is not possible" is also an answer, and to answer the part that the articles cover.
3. The model gets 10 articles instead of 5.

| With the large re-ranker | First version | Changes 1 and 2 | All three |
|---|---|---|---|
| Factuality | 0.533 | 0.578 | **0.608** |
| Context Recall | 0.664 | 0.699 | 0.729 |
| Supported claims | 0.950 | 0.952 | 0.961 |
| Declined | 23.0% | 14.5% | 11.0% |

All three together gain 0.075 in Factuality (0.040 to 0.111). The third change alone gains 0.030, which may be chance
(-0.003 to 0.064).

### Hiding the correct articles: the goal was not met

Here the correct articles are removed before the model answers. The goal was to decline at least 80%.

| | First version | Changes 1 and 2 | All three | Current version |
|---|---|---|---|---|
| Declined | 34.0% | 23.5% | 22.0% | 23.0% |
| Good answer from other articles | 32.0% | 31.5% | 40.0% | 36.0% |
| Partly right | 15.5% | 19.0% | 17.5% | 20.0% |
| Poor answer | 18.5% | 26.0% | 20.5% | 21.0% |

Many articles overlap, so some questions can still be answered well. But the changes that gave more good answers also made the
assistant decline less often. The poor answers are the most important thing to improve.

### Declining when the best score is low: not kept

The re-ranker gives every article a score. The idea was to decline when even the best score is low. I counted on the saved
answers, with a limit chosen so that about 10% of the good answers are lost. The limit was chosen on four fifths of the
questions and counted on the rest.

| | Poor answers avoided | Good answers lost |
|---|---|---|
| Normal | 4 of 25 | 13 of 113 |
| Correct articles hidden | 8 of 42 | 10 of 72 |

The score is almost the same for good and poor answers, so it cannot tell them apart. A good answer has the higher score in
only 58% of the pairs, where 50% is a coin toss.

### Checking the articles before answering: not kept

An extra call to Claude Haiku 5.5 first decides whether the articles hold the answer. If not, the assistant declines. The rule
was set before the run: keep it if it stops at least a quarter of the poor answers when the correct articles are hidden, and
the normal Factuality falls by at most 0.01.

| | Poor answers stopped | Good or partly right answers lost | Factuality |
|---|---|---|---|
| Normal | 8 of 25 | 12 of 152 | 0.605 to 0.557 |
| Correct articles hidden | 11 of 42 | 9 of 112 | 0.435 to 0.389 |

It met the first half of the rule but not the second.

### Training E5: not kept

`scripts/train_embeddings.py` trains the upper half of E5 on the same machine-written questions as the re-ranker. On 618 held-out
machine-written questions, Recall@5 rose from 0.977 to 0.990. On the development questions it did not help the full search:

| | Original E5 | Trained E5 | 95% interval for the difference |
|---|---|---|---|
| E5 alone, Recall@5 | 0.592 | 0.631 | -0.018 to 0.098 |
| E5 alone, nDCG@10 | 0.502 | 0.543 | 0.004 to 0.078 |
| Full search, Recall@5 | **0.642** | 0.618 | -0.065 to 0.015 |
| Full search, Recall@10 | **0.760** | 0.740 | -0.060 to 0.018 |

The rule was to switch only if more correct articles were among the 10 that the assistant reads. The machine-written questions
are too easy to teach the search much about real ones. The re-ranker was also trained on candidates from the original E5, and
it was not trained again here.

### The first search experiments

| Method | Recall@5 | nDCG@10 | Median time |
|---|---|---|---|
| BM25 | 0.392 | 0.346 | 0.3 ms |
| E5 | 0.557 | 0.467 | 27 ms |
| Hybrid | 0.578 | 0.506 | 28 ms |
| Hybrid + large re-ranker, 20 candidates | 0.648 | 0.525 | 323 ms |

These are from before the titles were added. Sorting 50 or 100 candidates instead of 20 was slower and not clearly better.

## Repeat the experiments

You need the setup from the main README. `OPENAI_API_KEY` is only needed for the GPT models.

```
python -m scripts.compare_search --methods bm25 bm25_rm3 e5 hybrid
python -m scripts.analyse_rm3
python -m scripts.train_reranker
python -m scripts.compare_reranking
python -m scripts.draw_speed_chart
python -m scripts.evaluate_answers --search bm25
python -m scripts.evaluate_answers --search tuned
python -m scripts.evaluate_answers --search tuned --remove-correct-articles
python -m scripts.compare_answers
python -m scripts.compare_judge
python -m scripts.check_newer_judge
python -m scripts.compare_answer_models
python -m scripts.analyse_decline_threshold
python -m scripts.analyse_answer_check
python -m scripts.train_embeddings
python -m scripts.compare_embeddings
```

The final test uses the same scripts with `--split final-test`, and `compare_judge` has `--judge gpt-4o`.

Each `evaluate_answers` run costs about 0.80 USD on the development questions. The whole final test cost about 21 USD, almost
all of it for GPT-4o. Answers from the models are saved in `cache/`,
so repeating a run on the same computer is free. The models can answer slightly differently on another computer.

## Files

| File | What is in it |
|---|---|
| `answers_development_*.jsonl` | Every question, answer, source and grade. `tuned` is the current version, `reranked` uses the large re-ranker |
| `answers_final-test_*.jsonl`, `search_final-test.csv`, `reranking_final-test.csv` | The same for the final test |
| `answer_check_development_*.jsonl` | The verdicts from the check before answering |
| `search_development.csv`, `reranking_development.csv`, `rm3_development.csv`, `embeddings_development.csv` | The search results |
| `review_items.json`, `human_ratings.json` | The answers I checked by hand, and my grades |
| `answers_final-test_tuned_sonnet.jsonl` | The answers from Sonnet 5.6, with the grades from both graders |
| `newer_judge_gpt-6.2-sol.json` | Every grade and reason from the check with a newer grader |
