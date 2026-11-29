from pathlib import Path
from typing import Dict, List

import numpy as np

from point_e.evals.npz_stream import NpzStreamer


def _write_shards(path: Path, shard_sizes: List[int]) -> Dict[str, np.ndarray]:
    total_size = sum(shard_sizes)
    expected = {
        "coordinates": np.arange(total_size * 3, dtype=np.float32).reshape(-1, 3),
        "labels": np.arange(total_size, dtype=np.int16),
    }
    offset = 0
    for index, shard_size in enumerate(shard_sizes):
        end = offset + shard_size
        np.savez(
            path / f"shard-{index:03}.npz",
            **{key: value[offset:end] for key, value in expected.items()},
        )
        offset = end
    return expected


def test_fragmented_shards_preserve_values_order_dtypes_and_truncation(tmp_path):
    expected = _write_shards(tmp_path, [2, 1, 4, 2])

    batches = list(
        NpzStreamer(f"{tmp_path}/*.npz[:8]").stream(
            batch_size=5, keys=["coordinates", "labels"]
        )
    )

    assert [len(batch["coordinates"]) for batch in batches] == [5, 3]
    for key, expected_array in expected.items():
        actual = np.concatenate([batch[key] for batch in batches])
        np.testing.assert_array_equal(actual, expected_array[:8])
        assert actual.dtype == expected_array.dtype
        assert actual.shape == expected_array[:8].shape


def test_many_fragments_are_concatenated_once_per_key(monkeypatch, tmp_path):
    expected = _write_shards(tmp_path, [1] * 8)
    concatenate_inputs = []
    original_concatenate = np.concatenate

    def counted_concatenate(arrays, *args, **kwargs):
        concatenate_inputs.append(sum(array.nbytes for array in arrays))
        return original_concatenate(arrays, *args, **kwargs)

    monkeypatch.setattr(np, "concatenate", counted_concatenate)

    batches = list(
        NpzStreamer(f"{tmp_path}/*.npz").stream(
            batch_size=8, keys=["coordinates", "labels"]
        )
    )

    assert len(batches) == 1
    assert len(concatenate_inputs) == 2
    assert sum(concatenate_inputs) == sum(array.nbytes for array in expected.values())


def test_complete_shards_need_no_concatenation(monkeypatch, tmp_path):
    _write_shards(tmp_path, [4, 4])
    original_concatenate = np.concatenate
    concatenate_calls = 0

    def counted_concatenate(arrays, *args, **kwargs):
        nonlocal concatenate_calls
        concatenate_calls += 1
        return original_concatenate(arrays, *args, **kwargs)

    monkeypatch.setattr(np, "concatenate", counted_concatenate)

    batches = list(
        NpzStreamer(f"{tmp_path}/*.npz").stream(
            batch_size=4, keys=["coordinates", "labels"]
        )
    )

    assert [len(batch["coordinates"]) for batch in batches] == [4, 4]
    assert concatenate_calls == 0
