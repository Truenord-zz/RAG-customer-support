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

## Results

See [results/README.md](results/README.md). The numbers are from the development questions. The final test has not been run.
