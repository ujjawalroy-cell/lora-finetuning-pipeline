"""Retrieval-augmented few-shot prompting: the strongest "no training" baseline.

Before claiming fine-tuning was necessary, we should beat the cheaper alternative a
sceptical reviewer would suggest first: "just show the model some examples". For
every clause we retrieve the k most similar *training* clauses (TF-IDF cosine) and
put them in the prompt as solved examples. This is RAG applied to classification.

Only the train split is ever retrieved from, so a test clause can never see itself
or its validation/test neighbours.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from lora_pipeline.data.dedupe import make_vectorizer
from lora_pipeline.task import Demo


class KnnRetriever:
    def __init__(self, records: Sequence[dict[str, Any]]):
        self.records = list(records)
        texts = [r["input"] for r in self.records]
        self.vectorizer = make_vectorizer().fit(texts)
        self.matrix = self.vectorizer.transform(texts)

    def demos(self, text: str, k: int) -> list[Demo]:
        sims = (self.vectorizer.transform([text]) @ self.matrix.T).toarray().ravel()
        top = np.argsort(-sims)[:k]
        # Most similar example goes last, i.e. closest to the question being asked.
        return [Demo(self.records[i]["input"], self.records[i]["output"]) for i in reversed(top)]
