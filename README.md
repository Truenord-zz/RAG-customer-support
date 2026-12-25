# Customer support assistant that shows its sources

A customer asks a question. The assistant finds the right help articles, writes a short answer and shows which articles
it used. If the articles do not hold the answer, it should say so instead of guessing.

![The demo page with an answer and its sources](docs/demo.jpg)

**Why not just ask a chatbot?** A language model on its own can make up an answer that sounds right. Here it may only use
the company's own help articles, so every answer can be checked. This is called RAG, retrieval-augmented generation:
first search, then write.

The project uses [WixQA](https://huggingface.co/datasets/Wix/WixQA), a public dataset from Wix with 6,221 help articles
and real types of customer questions with reference answers (MIT license).

## How it works

1. **Search.** Two methods look for articles. One matches words, the other matches meaning, so "get my money back" can
   find an article about refunds. The two lists are combined.
2. **Sort.** A small model reads the 20 best candidates and puts the most relevant first. I trained it further on 5,531
   example questions.
3. **Answer.** A language model (Claude Haiku 5.5) gets the 10 best articles. It must point to its sources or decline.
   The code rejects an answer that has no source, or that points to an article it was never given.

## Does it work?

I compared it with a simple version that only searches by matching words. Both answered the same 200 real
customer questions, which have reference answers written by support experts. I had not used these questions to choose any
settings, and the test was run once. A language model from another company (GPT-4o) graded every answer against the
reference answer.

| Out of 200 questions | Simple word search | This project |
|---|---|---|
| Good answer | 133 | **160** |
| Partly right | 28 | 22 |
| Poor answer | 19 | 7 |
| Declined to answer | 20 | 11 |

The average score rose from 0.71 to 0.82 on a scale from 0 to 1. The gain is larger than chance alone would explain (95%
interval: 0.06 to 0.16). Half of the answers were ready within about 2 seconds.

**A second opinion.** GPT-4o is an older model, so afterwards I let a newer one (GPT-6.2 Sol) grade the same answers again.
It was stricter. It also gave this project the higher average score (0.65 against 0.57), and it counted 22 poor or declined
answers against 52 for the simple version. But it saw only 109 good answers against 99, which may be chance. So the
safest conclusion is that this project gives fewer bad answers, not that it gives many more very good ones.

The automatic grader is not perfect. I graded 30 other answers by hand, and we agreed on whether the answer was good in 22 of
them.

## What it gets wrong

- **It rarely declines when the right article is missing.** When I hid the correct articles, it declined only 22 of 200
  questions. In 113 cases it still found a good answer in other articles, but 20 answers were poor. My goal was to decline
  80%.
- **It sometimes declines when it could have helped.** In 8 of the 11 declined questions, the articles held at least half of
  the answer. One customer asked about refunds for a "Premium Light" plan. The assistant had the refund rules for Premium
  plans, but declined because the name "Light" was not there.
- **The sorting step may not be worth it.** With it, the search found slightly more of the right articles, both during
  development and in the final test. But the gain is so small that it may be chance.

## What could make it better

I tried three ideas, and none of them was good enough to keep:

- **Decline when the best article is a weak match.** It removed more good answers than poor ones.
- **Check before writing** whether the articles hold the answer. It stopped some poor answers, but too many useful ones too.
- **Train the meaning-based search.** It found no more of the right articles once the results were sorted.

My next steps would be:

1. **Train on more realistic questions.** The training questions are written by a machine and are much easier than what
   customers ask.
2. **Ask the customer back** when the question is unclear, instead of guessing or declining.

It is a demo, not a finished product. Real customers should not use it without a person checking the answers.

## Try it

You need Python 3.12, an API key from Anthropic and preferably an NVIDIA graphics card. Without one, the first start is
slow, because the program has to read all the articles once.

```
pip install -r requirements.txt
```

Copy `.env.example` to `.env`, write your key after `ANTHROPIC_API_KEY=` and start the demo:

```
python -m uvicorn support_rag.api:app
```

Then open http://127.0.0.1:8000.

The demo starts with the original small sorting model. To use the trained one, run `python -m scripts.train_reranker`
first. It takes about 40 minutes on an RTX 2060 SUPER.

## Find your way around

| Folder | What is in it |
|---|---|
| `support_rag/` | The assistant: search, sorting, answers, grading and the demo page |
| `scripts/` | Training and the experiments |
| `results/` | [All results explained](results/README.md), and every answer with its grade |
| `docs/` | Slides about the project in [English](docs/presentation-en.pptx) and [Danish](docs/presentation-da.pptx) |
| `tests/` | Automatic tests, which run on GitHub at every change |
