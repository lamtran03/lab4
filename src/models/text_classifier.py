from typing import List, Dict
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import numpy as np

class TextClassifier:


    def __init__(self, vectorizer):

        self.vectorizer = vectorizer
        self._model = None

    def fit(self, texts: List[str], labels: List[int]):

        X = self.vectorizer.fit_transform(texts)
        model = LogisticRegression(solver='liblinear', max_iter=200)
        model.fit(X, labels)
        self._model = model
        return self

    def predict(self, texts: List[str]) -> List[int]:

        if self._model is None:
            raise RuntimeError("Model not trained. Call fit(...) first.")
        X = self.vectorizer.transform(texts)
        preds = self._model.predict(X)
        return preds.tolist()

    def evaluate(self, y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
        """
        Compute accuracy, precision, recall, f1 (binary).
        """
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        metrics = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0))
        }
        return metrics
