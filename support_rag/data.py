from datasets import load_dataset

DATASET_NAME = "Wix/WixQA"


def load_articles():
    return load_dataset(DATASET_NAME, "wix_kb_corpus")["train"].to_list()


def load_development_questions():
    return load_dataset(DATASET_NAME, "wixqa_simulated")["train"].to_list()


def load_questions(split):
    return load_development_questions() if split == "development" else load_final_test_questions()


def load_synthetic_questions():
    return load_dataset(DATASET_NAME, "wixqa_synthetic")["train"].to_list()


def load_final_test_questions():
    return load_dataset(DATASET_NAME, "wixqa_expertwritten")["train"].to_list()
