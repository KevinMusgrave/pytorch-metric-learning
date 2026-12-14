import pytest
import torch

from pytorch_metric_learning.samplers import FixedSetOfPairs, FixedSetOfTriplets
from pytorch_metric_learning.samplers._sampling import choose


@pytest.mark.parametrize("members", [1, 2, 17, 1023, 1024, 4096])
@pytest.mark.parametrize("size", [0, 1, 2, 4])
def test_member_draws_keep_support_replacement_and_seed(members, size):
    indices = torch.arange(members) * 7 + 3
    original = indices.clone()
    first_generator = torch.Generator().manual_seed(19)
    second_generator = torch.Generator().manual_seed(19)
    for _ in range(3):
        first = choose(indices, size, first_generator)
        second = choose(indices, size, second_generator)
        assert first.shape == (size,)
        assert first.dtype == indices.dtype
        assert torch.isin(first, indices).all()
        torch.testing.assert_close(first, second)
        if members >= size:
            assert len(torch.unique(first)) == size
    torch.testing.assert_close(indices, original)


@pytest.mark.parametrize("members", [1024, 4096])
@pytest.mark.parametrize("size", [1, 2])
def test_large_member_draws_cover_positions_without_bias(members, size):
    indices = torch.arange(members)
    generator = torch.Generator().manual_seed(123)
    samples = torch.stack([choose(indices, size, generator) for _ in range(8192)])
    bins = samples * 8 // members
    for column in range(size):
        counts = torch.bincount(bins[:, column], minlength=8)
        assert torch.all((counts - 1024).abs() < 160)
    if size == 2:
        assert torch.all(samples[:, 0] != samples[:, 1])
        joint = torch.bincount(bins[:, 0] * 8 + bins[:, 1], minlength=64)
        assert torch.all((joint - 128).abs() < 55)


@pytest.mark.parametrize("kind", [FixedSetOfPairs, FixedSetOfTriplets])
def test_fixed_tuples_sample_large_classes_and_replay(kind):
    members = 4096
    labels = ["first"] * members + ["second"] * members

    def create():
        options = {"generator": torch.Generator().manual_seed(71)}
        if kind is FixedSetOfPairs:
            return kind(labels, 40, batch_size=8, **options)
        return kind(labels, 40, **options)

    first, second = create(), create()
    assert list(first) == list(second)
    if kind is FixedSetOfPairs:
        pairs = first.fixed_set_of_pairs
        same_class = pairs[:, 0] // members == pairs[:, 1] // members
        assert same_class.sum() == 20
        assert torch.all(pairs[:, 0] != pairs[:, 1])
    else:
        triplets = first.fixed_set_of_triplets
        assert torch.all(triplets[:, 0] // members == triplets[:, 1] // members)
        assert torch.all(triplets[:, 0] // members != triplets[:, 2] // members)
        assert torch.all(triplets[:, 0] != triplets[:, 1])
