"""
The single most important abstraction in this project.

Every retriever -- BM25, dense vector, or anything added later (SPLADE,
a second embedding model, a metadata filter pass) -- implements this same
interface. Fusion logic in retrieval/fusion.py only ever talks to this
interface, so adding a third retriever never requires touching fusion code.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class ScoredDoc:
    doc_id: str
    score: float
    text: str | None = None  # populated when the retriever has it cheaply


class Retriever(ABC):
    name: str

    @abstractmethod
    def search(self, query: str, k: int) -> list[ScoredDoc]:
        """Return up to k (doc_id, score) results, sorted best-first.
        Must return [] (not raise) when the index is empty or the query
        matches nothing -- callers rely on graceful degradation."""
        raise NotImplementedError
