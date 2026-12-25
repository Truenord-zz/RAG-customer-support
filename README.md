# Customer support assistant that shows its sources

A customer asks a question. The assistant finds the right help articles, writes a short answer and shows which articles
it used. If the articles do not hold the answer, it should say so instead of guessing.

![The demo page with an answer and its sources](docs/demo.png)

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
3. **Answer.** A language model (Claude Sonnet 5.6) gets the 10 best articles. It must point to its sources or decline.
   The code rejects an answer that has no source, or that points to an article it was never given.

## Does it work?

I compared three versions and changed one part at a time, so each step can be measured. All three answered the same 200 real
customer questions, which have reference answers written by support experts. A language model from another company
(GPT-6.2 Sol) graded every answer against the reference answer.

| Out of 200 questions | Simple version | Better search | Final solution |
|---|---|---|---|
| Search | Words only | Words, meaning and sorting | Words, meaning and sorting |
| Language model | Claude Haiku 5.5 | Claude Haiku 5.5 | Claude Sonnet 5.6 |
| Good answer | 99 | 109 | **126** |
| Partly right | 49 | 69 | 59 |
| Poor answer | 32 | 11 | 10 |
| Declined to answer | 20 | 11 | 5 |

- **Poor or declined answers fell by more than 70%,** from 52 to 15.
- **Better search removed most of them,** with the same language model.
- **Sonnet then gave more good answers** from the same articles.

An older grader, GPT-4o, was milder but put the three versions in the same order: 133, 160 and 175 good answers, and 39, 18
and 9 poor or declined. Half of the answers from the final solution were ready within about 5 seconds.
[All results](results/README.md) has the details, including how well the graders agree with me.

## Good to know

- The two versions with Haiku were compared in a test that was planned in advance. Sonnet and GPT-6.2 Sol were added
  afterwards on the same questions.
- The assistant can still answer when the right article is missing. I tested that with Haiku, and it declined less often than
  I had aimed for.
- It is a demo, not a finished product. Real customers should not use it without a person checking the answers.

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
