# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The LanceDB Authors

import sys
from types import ModuleType
from unittest.mock import Mock

import pyarrow as pa
import pytest

from lancedb.rerankers import CrossEncoderReranker
from lancedb.rerankers import cross_encoder


@pytest.mark.parametrize("batch_size", [0, -1, 1.5, 32.0, True, False, "32", None])
def test_invalid_batch_size(batch_size, monkeypatch):
    monkeypatch.setattr(
        cross_encoder,
        "attempt_import_or_raise",
        lambda *_: pytest.fail("validation should run before importing torch"),
    )
    with pytest.raises(ValueError, match="batch_size must be a positive integer"):
        CrossEncoderReranker(device="cpu", batch_size=batch_size)


@pytest.mark.parametrize("batch_size", [1, 32])
def test_valid_batch_size(batch_size, monkeypatch):
    monkeypatch.setattr(cross_encoder, "attempt_import_or_raise", lambda *_: object())
    reranker = CrossEncoderReranker(device="cpu", batch_size=batch_size)

    assert reranker.batch_size == batch_size


@pytest.mark.parametrize(
    ("method", "score_column", "preserved_column"),
    [("rerank_vector", "_distance", "_score"), ("rerank_fts", "_score", "_distance")],
)
@pytest.mark.parametrize(
    ("return_score", "has_score"),
    [("relevance", False), ("relevance", True), ("all", True)],
)
def test_rerank_score_columns(
    method, score_column, preserved_column, return_score, has_score, monkeypatch
):
    if "torch" not in sys.modules:
        monkeypatch.setitem(sys.modules, "torch", ModuleType("torch"))
    reranker = CrossEncoderReranker(device="cpu", return_score=return_score)
    monkeypatch.setattr(
        CrossEncoderReranker, "model", Mock(predict=Mock(return_value=[0.25, 0.75]))
    )
    columns = {"text": ["first", "second"], preserved_column: [10.0, 20.0]}
    if has_score:
        columns[score_column] = [1.0, 2.0]

    result = getattr(reranker, method)("query", pa.table(columns))

    expected = {
        "text": ["second", "first"],
        preserved_column: [20.0, 10.0],
        "_relevance_score": [0.75, 0.25],
    }
    if return_score == "all":
        expected[score_column] = [2.0, 1.0]
    assert result.to_pydict() == expected
