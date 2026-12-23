# Customer support RAG

Answers customer support questions from a knowledge base of 6,221 help articles and cites its sources.
Data: [WixQA](https://huggingface.co/datasets/Wix/WixQA) by Wix.com AI Research (MIT).

## Run

```
pip install -r requirements.txt
python -m scripts.check_data
python -m scripts.compare_search --methods bm25
python -m scripts.compare_search --methods bm25 e5 hybrid
python -m scripts.compare_reranking
python -m scripts.evaluate_answers --questions 10
python -m scripts.evaluate_answers --search bm25
python -m scripts.evaluate_answers
python -m scripts.evaluate_answers --remove-correct-articles
pytest
```

Methods are compared on `wixqa_simulated`. `wixqa_expertwritten` is held out for the final test.

## Demo

Copy `.env.example` to `.env`, fill in `ANTHROPIC_API_KEY` and start the server:

```
python -m uvicorn support_rag.api:app
```

Open http://127.0.0.1:8000. `POST /ask` takes `{"question": "..."}` and returns the answer, its sources and the time for
each step. The first start computes the E5 embeddings, which took 7 minutes on an RTX 2060 SUPER.

## Results

See [results/README.md](results/README.md). The numbers are from the development questions. The final test has not been run.
