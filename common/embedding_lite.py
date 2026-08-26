"""
A dependency-free stand-in for a sentence-transformer embedding model.

This exists ONLY for environments without network access to download real
pretrained weights (bge-small-en-v1.5 is ~130MB from the Hugging Face Hub --
not something you can vendor by hand). It builds "dense-ish" vectors via
TF-IDF followed by truncated SVD (i.e. latent semantic analysis) using only
scikit-learn, which is commonly available offline.

IMPORTANT HONESTY NOTE, worth understanding for the interview: this is NOT
a semantic embedding model. TF-IDF+SVD captures co-occurrence statistics
within THIS corpus (words that tend to appear together get similar SVD
components) -- it has no notion of meaning learned from billions of tokens
the way bge-small does, and it cannot generalize to synonyms it never saw
co-occur in the corpus. It is useful here for exactly one purpose: proving
the *pipeline plumbing* (index build, retrieval interface, RRF fusion, API
contract) is wired correctly, using a genuinely different scoring
mechanism than BM25 so fusion has two real, independent signals to combine.

On your own machine:
    pip install sentence-transformers
and indexing/build_vector_index.py will automatically prefer the real
model -- this file is a safety net, not the recommended path. Swapping it
out requires no changes to retrieval/fusion.py or the API layer, because
both stand behind the same Retriever interface.
"""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD


class TfidfSvdEmbedder:
    """Mimics the subset of SentenceTransformer's interface this project
    uses: `.encode(texts, normalize_embeddings=True) -> np.ndarray`."""

    def __init__(self, n_components: int = 128, random_state: int = 42):
        self.n_components = n_components
        self.random_state = random_state
        self.vectorizer: TfidfVectorizer | None = None
        self.svd: TruncatedSVD | None = None
        self._fitted = False

    def fit(self, corpus_texts: list[str]):
        """Fit TF-IDF + SVD on the corpus. Must be called once at index
        build time; encode() afterward (including at query time) reuses
        this fitted transform -- this mirrors how a real embedding model's
        weights are frozen after training and just used for inference.

        stop_words='english': found empirically while testing this exact
        module -- without it, generic template words shared across every
        synthetic topic (e.g. "used", "provides", "system") diluted the
        SVD components enough that an unrelated topic sometimes won on
        cosine similarity. Same root cause as the BM25 stopword bug found
        in common/tokenizer.py, different mechanism (SVD component
        dilution vs. term-frequency tiebreaking), same fix category.
        """
        self.vectorizer = TfidfVectorizer(stop_words="english")
        tfidf = self.vectorizer.fit_transform(corpus_texts)
        # n_components can't exceed min(n_samples, n_features) - 1 for SVD;
        # also cap well below that on small corpora, since a near-full-rank
        # SVD just reproduces raw TF-IDF's noise rather than finding real
        # latent structure.
        n_comp = min(self.n_components, min(tfidf.shape) - 1, max(2, len(corpus_texts) // 2))
        self.svd = TruncatedSVD(n_components=max(2, n_comp), random_state=self.random_state)
        self.svd.fit(tfidf)
        self._fitted = True
        return self

    def encode(self, texts: list[str], normalize_embeddings: bool = True,
               batch_size: int = 64, show_progress_bar: bool = False) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("TfidfSvdEmbedder.fit() must be called before encode()")
        tfidf = self.vectorizer.transform(texts)
        dense = self.svd.transform(tfidf)
        if normalize_embeddings:
            norms = np.linalg.norm(dense, axis=1, keepdims=True)
            norms[norms == 0] = 1.0  # avoid divide-by-zero for empty/unmatched text
            dense = dense / norms
        return dense
