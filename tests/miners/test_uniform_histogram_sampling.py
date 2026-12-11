from collections import Counter
from unittest.mock import patch

import pytest
import torch

from pytorch_metric_learning.miners import UniformHistogramMiner

from .. import TEST_DEVICE, TEST_DTYPES


@pytest.mark.parametrize("dtype", TEST_DTYPES)
def test_each_rank_preserves_bin_order_and_candidate_multiplicity(dtype):
    distances = torch.tensor([0.5, 1, 0, 1, 0.5, 1], device=TEST_DEVICE, dtype=dtype)
    anchors = torch.tensor([3, 2, 0, 2, 3, 2], device=TEST_DEVICE)
    others = torch.tensor([7, 4, 2, 4, 8, 5], device=TEST_DEVICE)

    def every_rank(high, size, *, device):
        return torch.arange(size[0], device=device) % high

    with patch("torch.randint", side_effect=every_rank):
        a, p = UniformHistogramMiner(num_bins=3).uniformly_distributed_pairs(
            distances, anchors, others, 6
        )

    pairs = list(zip(a.tolist(), p.tolist(), strict=True))
    assert pairs[:6] == [(0, 2)] * 6
    assert Counter(pairs[6:12]) == {(3, 7): 3, (3, 8): 3}
    assert Counter(pairs[12:]) == {(2, 4): 4, (2, 5): 2}


@pytest.mark.parametrize("limit", [None, 2])
@pytest.mark.parametrize("same_class", [False, True])
def test_seed_repeats_public_selection_with_optional_tuple_cap(limit, same_class):
    generator = torch.Generator().manual_seed(21)
    embeddings = torch.randn(12, 4, generator=generator).to(TEST_DEVICE)
    labels = torch.arange(12, device=TEST_DEVICE) % (1 if same_class else 3)
    miner = UniformHistogramMiner(
        num_bins=7, pos_per_bin=5, neg_per_bin=4, tuples_per_anchor=limit
    )
    torch.manual_seed(8)
    first = miner(embeddings, labels)
    torch.manual_seed(8)
    second = miner(embeddings, labels)
    for left, right in zip(first, second, strict=True):
        assert torch.equal(left, right)
    a, p, b, n = first
    assert torch.all(labels[a] == labels[p])
    assert torch.all(labels[b] != labels[n])
    if same_class:
        assert len(b) == len(n) == 0
    if limit is not None:
        for indices in (a, b):
            assert torch.all(torch.bincount(indices, minlength=12) <= limit)


@pytest.mark.parametrize("num_pairs", [0, -1])
def test_nonpositive_sample_counts_keep_the_sampling_error(num_pairs):
    distances = torch.tensor([0.0, 0.5, 1.0], device=TEST_DEVICE)
    indices = torch.arange(3, device=TEST_DEVICE)
    with pytest.raises(RuntimeError, match="cannot sample n_sample <= 0 samples"):
        UniformHistogramMiner().uniformly_distributed_pairs(
            distances, indices, indices, num_pairs
        )
