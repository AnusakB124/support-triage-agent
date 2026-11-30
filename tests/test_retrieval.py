from copy import deepcopy

import pytest

from tests.api_stub import embedding_client
from triage.retrieval import Retriever, cosine_similarity

DOCUMENTS = [
    {"id": "a", "title": "Labels", "content": "Thermal labels", "applies_to": ["thermal"], "version": 1, "synthetic": True},
    {"id": "b", "title": "Billing", "content": "Payment records", "applies_to": ["all"], "version": 1, "synthetic": True},
]


def test_search_ranks_actual_vectors_and_keeps_matching_metadata(tmp_path):
    requests = []
    client = embedding_client([[[1.0, 0.0], [0.0, 1.0]], [[0.1, 0.9]]], requests)
    retriever = Retriever(client, DOCUMENTS, tmp_path / "kb.json")
    result = retriever.search("payment", top_k=1)
    assert result[0]["id"] == "b"
    assert result[0]["evidence_id"] == "kb:b"
    assert result[0]["content"] == "Payment records"
    assert result[0]["applies_to"] == ["all"]
    assert len(requests) == 2


def test_cache_reuses_embeddings_but_rebuilds_for_changed_text_or_model(tmp_path):
    requests = []
    client = embedding_client([[[1, 0], [0, 1]], [[1, 0], [0, 1]], [[1, 0], [0, 1]]], requests)
    path = tmp_path / "kb.json"
    first = Retriever(client, DOCUMENTS, path)
    fingerprint = first.index()["fingerprint"]
    assert Retriever(client, DOCUMENTS, path).index()["fingerprint"] == fingerprint
    assert len(requests) == 1
    changed = deepcopy(DOCUMENTS)
    changed[0]["content"] += " changed"
    assert Retriever(client, changed, path).index()["fingerprint"] != fingerprint
    assert Retriever(client, changed, path, model="another-model").index()["model"] == "another-model"
    assert len(requests) == 3


def test_bad_vectors_and_duplicate_document_ids_are_rejected(tmp_path):
    with pytest.raises(ValueError):
        cosine_similarity([1, 0], [1])
    with pytest.raises(ValueError):
        cosine_similarity([0, 0], [1, 0])
    with pytest.raises(ValueError, match="unique"):
        Retriever(None, [DOCUMENTS[0], DOCUMENTS[0]], tmp_path / "kb.json")
