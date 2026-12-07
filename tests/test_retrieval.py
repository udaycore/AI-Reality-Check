"""Offline tests for claim processing, embeddings, and FAISS retrieval."""

import numpy as np
import pytest

from src.data_loader import Evidence
from src.embeddings import ModelLoadError, SentenceTransformerEncoder
from src.evidence_retrieval import EvidenceRetrievalError, EvidenceRetriever
from src.preprocessing import ClaimProcessingError, extract_claims, normalize_text


class MappingEncoder:
    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self.vectors = vectors

    def encode(self, texts):
        return np.asarray([self.vectors[text] for text in texts], dtype=np.float32)


def evidence(text: str, evidence_id: str) -> Evidence:
    return Evidence(evidence_id, text, "Test source", f"https://example.org/{evidence_id}")


def test_normalize_text_collapses_whitespace_and_preserves_wording() -> None:
    assert normalize_text("  One\n claim.  ") == "One claim."


def test_extract_claims_splits_sentences() -> None:
    assert extract_claims("First claim. Second claim!") == ["First claim.", "Second claim!"]


@pytest.mark.parametrize("claim", [None, "", " \t ", "x" * 2001])
def test_claim_processing_rejects_invalid_claims(claim) -> None:
    with pytest.raises(ClaimProcessingError):
        normalize_text(claim)


def test_retriever_ranks_evidence_and_preserves_metadata() -> None:
    records = [evidence("aligned evidence", "a"), evidence("other evidence", "b")]
    encoder = MappingEncoder({"aligned evidence": [1, 0], "other evidence": [0, 1], "query": [1, 0]})
    retriever = EvidenceRetriever(encoder)
    retriever.build(records)

    [hit] = retriever.search("query", top_k=1)

    assert hit.evidence.evidence_id == "a"
    assert hit.evidence.url == "https://example.org/a"
    assert hit.similarity == pytest.approx(1.0)


def test_retriever_limits_results_to_index_size() -> None:
    record = evidence("only evidence", "one")
    retriever = EvidenceRetriever(MappingEncoder({"only evidence": [1, 0], "query": [1, 0]}))
    retriever.build([record])

    assert len(retriever.search("query", top_k=9)) == 1


def test_retriever_similarity_threshold_drops_irrelevant_candidates() -> None:
    records = [evidence("matching", "match"), evidence("orthogonal", "other")]
    encoder = MappingEncoder(
        {"matching": [1, 0], "orthogonal": [0, 1], "query": [1, 0]}
    )
    retriever = EvidenceRetriever(encoder, min_similarity=0.25)
    retriever.build(records)

    hits = retriever.search("query", top_k=2)

    assert [hit.evidence.evidence_id for hit in hits] == ["match"]
    assert hits[0].similarity >= 0.25


def test_retriever_threshold_can_be_overridden_per_query() -> None:
    record = evidence("orthogonal", "one")
    retriever = EvidenceRetriever(
        MappingEncoder({"orthogonal": [0, 1], "query": [1, 0]}), min_similarity=0.5
    )
    retriever.build([record])

    assert retriever.search("query") == []
    assert len(retriever.search("query", min_similarity=0.0)) == 1


@pytest.mark.parametrize("threshold", [-1.1, 1.1])
def test_retriever_rejects_out_of_range_threshold(threshold) -> None:
    with pytest.raises(ValueError, match="between -1.0 and 1.0"):
        EvidenceRetriever(MappingEncoder({}), min_similarity=threshold)


def test_retriever_rejects_empty_build_and_unbuilt_search() -> None:
    retriever = EvidenceRetriever(MappingEncoder({}))
    with pytest.raises(EvidenceRetrievalError, match="No evidence"):
        retriever.build([])
    with pytest.raises(EvidenceRetrievalError, match="not been indexed"):
        retriever.search("query")


def test_retriever_rejects_duplicate_evidence_ids_before_encoding() -> None:
    class NeverEncode:
        def encode(self, _texts):
            raise AssertionError("duplicate IDs must be checked before encoding")

    retriever = EvidenceRetriever(NeverEncode())
    records = [
        Evidence(7, "first passage", "Test source"),
        Evidence("7", "second passage", "Test source"),
    ]

    with pytest.raises(EvidenceRetrievalError, match="IDs must be unique"):
        retriever.build(records)


def test_retriever_rejects_invalid_query_and_top_k() -> None:
    retriever = EvidenceRetriever(MappingEncoder({"record": [1, 0], "query": [1, 0]}))
    retriever.build([evidence("record", "one")])
    with pytest.raises(EvidenceRetrievalError, match="non-empty"):
        retriever.search(" ")
    with pytest.raises(EvidenceRetrievalError, match="at least 1"):
        retriever.search("query", top_k=0)


def test_sentence_encoder_reports_model_load_failure(monkeypatch) -> None:
    def fail_import(_):
        raise OSError("offline")

    import builtins

    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "sentence_transformers":
            fail_import(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    with pytest.raises(ModelLoadError, match="Check network access"):
        SentenceTransformerEncoder("missing/model").encode(["claim"])
