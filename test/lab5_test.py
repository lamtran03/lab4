import argparse
from datasets import load_dataset
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from src.models.text_classifier import TextClassifier
import random

def prepare_dataset(sample_size=5000, random_seed=42):
    ds = load_dataset("zeroshot/twitter-financial-news-sentiment")
    from datasets import concatenate_datasets

    all_splits = [ds[k] for k in ds.keys()]
    full = concatenate_datasets(all_splits)


    def filter_non_neutral(example):
        return example["label"] != 1

    filtered = full.filter(filter_non_neutral)
    def map_label(example):
        example["label"] = 1 if example["label"] == 2 else 0
        return example
    filtered = filtered.map(map_label)

    texts = [t for t in filtered["text"]]
    labels = [int(l) for l in filtered["label"]]

    total = len(texts)
    if sample_size is not None and sample_size < total:
        random.seed(random_seed)
        idx = random.sample(range(total), sample_size)
        texts = [texts[i] for i in idx]
        labels = [labels[i] for i in idx]

    return texts, labels

def main(sample_size=5000, test_size=0.2, random_seed=42):
    print(f"Loading and preparing dataset (sample_size={sample_size})...")
    texts, labels = prepare_dataset(sample_size=sample_size, random_seed=random_seed)
    print(f"Prepared {len(texts)} samples (binary: 0=neg, 1=pos)")

    X_train_texts, X_test_texts, y_train, y_test = train_test_split(
        texts, labels, test_size=test_size, random_state=random_seed, stratify=labels
    )

    vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1,2), min_df=2)
    clf = TextClassifier(vectorizer=vectorizer)
    clf.fit(X_train_texts, y_train)
    preds = clf.predict(X_test_texts)
    metrics = clf.evaluate(y_test, preds)

    print("Baseline (LogisticRegression) metrics:")
    for k,v in metrics.items():
        print(f"  {k}: {v:.4f}")

    assert len(preds) == len(y_test), "Number of predictions must equal number of test labels"

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample_size", type=int, default=5000, help="Number of samples to use (after dropping neutral)")
    parser.add_argument("--test_size", type=float, default=0.2, help="Test fraction")
    args = parser.parse_args()
    main(sample_size=args.sample_size, test_size=args.test_size)
