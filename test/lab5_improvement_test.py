import argparse
from datasets import load_dataset
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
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

def evaluate(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }

def main(sample_size=5000, test_size=0.2, random_seed=42):
    print("Preparing dataset...")
    texts, labels = prepare_dataset(sample_size=sample_size, random_seed=random_seed)
    print(f"{len(texts)} samples loaded (after dropping neutral).")

    X_train_texts, X_test_texts, y_train, y_test = train_test_split(
        texts, labels, test_size=test_size, random_state=random_seed, stratify=labels
    )

    vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1,2), min_df=2)
    X_train = vectorizer.fit_transform(X_train_texts)
    X_test = vectorizer.transform(X_test_texts)

    model = MultinomialNB()
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    metrics = evaluate(y_test, preds)

    print("Improved model (MultinomialNB) metrics:")
    for k,v in metrics.items():
        print(f"  {k}: {v:.4f}")


    assert len(preds) == len(y_test)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample_size", type=int, default=5000)
    parser.add_argument("--test_size", type=float, default=0.2)
    args = parser.parse_args()
    main(sample_size=args.sample_size, test_size=args.test_size)
