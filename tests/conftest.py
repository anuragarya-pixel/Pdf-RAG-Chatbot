"""Shared test helpers. Tests run offline: no Groq key, no model download."""

import hashlib
import math
import re
import sys
from pathlib import Path

import pytest
from langchain_core.embeddings import Embeddings

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SAMPLE_PDF = ROOT / "sample_docs" / "nimbus_labs_handbook.pdf"


class KeywordEmbeddings(Embeddings):
    """Tiny bag-of-words embedding so retrieval can be tested without a real model."""

    dim = 512

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            if len(word) > 2:
                word = word[:6]  # crude stemming: "allowance" ~ "allowances"
                vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts):
        return [self._embed(t) for t in texts]

    def embed_query(self, text):
        return self._embed(text)


@pytest.fixture
def embeddings():
    return KeywordEmbeddings()


@pytest.fixture
def sample_pdf():
    return SAMPLE_PDF
