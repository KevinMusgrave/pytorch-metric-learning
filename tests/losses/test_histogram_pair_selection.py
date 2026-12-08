import itertools

import pytest
import torch
import torch.nn.functional as F

from pytorch_metric_learning.losses import HistogramLoss

from .. import TEST_DEVICE


def triplet_pair_sets(labels, indices):
    if indices is None:
        triplets = [
            (a, p, n)
            for a, p, n in itertools.product(range(len(labels)), repeat=3)
            if a != p and labels[a] == labels[p] and labels[a] != labels[n]
        ]
    elif len(indices) == 3:
        triplets = list(zip(*indices, strict=True))
    else:
        anchors_p, positives, anchors_n, negatives = indices
        triplets = [
            (a, p, n)
            for a, p in zip(anchors_p, positives, strict=True)
            for b, n in zip(anchors_n, negatives, strict=True)
            if a == b
        ]
    positive = {tuple(sorted((a, p))) for a, p, _ in triplets}
    negative = {tuple(sorted((a, n))) for a, _, n in triplets}
    return positive, negative


def direct_histogram_loss(matrix, labels, indices, num_bins=8):
    positive, negative = triplet_pair_sets(labels, indices)
    if not positive:
        return matrix.reshape(-1)[:0].sum()
    nodes = torch.linspace(
        -1, 1, num_bins + 1, dtype=matrix.dtype, device=matrix.device
    )

    def density(pairs):
        values = torch.stack([matrix[a, b] for a, b in sorted(pairs)])
        triangles = (1 - (values[:, None] - nodes).abs() / (2 / num_bins)).clamp_min(0)
        return triangles.mean(0)

    return (density(negative) * density(positive).cumsum(0)).sum()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "labels",
    [
        [0, 0, 1, 1, 2, 3],
        [0, 1, 0, 2, 1, 2],
        [0, 0, 0, 0, 0, 0],
        [0, 1, 2, 3, 4, 5],
    ],
)
def test_histograms_keep_triplet_pair_sets_and_embedding_gradients(dtype, labels):
    embeddings = torch.randn(6, 5, dtype=dtype, device=TEST_DEVICE, requires_grad=True)
    labels_tensor = torch.tensor(labels, device=TEST_DEVICE)
    actual = HistogramLoss(num_bins=8)(embeddings, labels_tensor)
    normalized = F.normalize(embeddings, dim=1)
    expected = direct_histogram_loss(normalized @ normalized.T, labels, None)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(
        torch.autograd.grad(actual, embeddings)[0],
        torch.autograd.grad(expected, embeddings)[0],
        rtol=1e-5,
        atol=1e-7,
    )


@pytest.mark.parametrize(
    "indices",
    [
        ([0, 0, 1, 3, 5], [1, 1, 0, 4, 2], [0, 0, 1, 2, 3], [2, 3, 3, 4, 0]),
        ([0, 0, 1, 3], [1, 1, 0, 4], [2, 3, 2, 0]),
        ([0, 1], [1, 0], [2, 3], [3, 2]),
        ([0, 1], [1, 0], [], []),
        ([], [], [], []),
        ([], [], []),
    ],
)
@pytest.mark.parametrize("supply_labels", [False, True])
def test_mined_candidates_preserve_values_and_matrix_gradients(indices, supply_labels):
    embeddings = torch.randn(6, 5, device=TEST_DEVICE, requires_grad=True)
    matrix = torch.linspace(-0.9, 0.9, 36, device=TEST_DEVICE, dtype=torch.float64)
    matrix = matrix.reshape(6, 6).requires_grad_()
    labels = [0, 0, 1, 2, 2, 3]
    labels_tensor = torch.tensor(labels, device=TEST_DEVICE) if supply_labels else None
    tuples = tuple(torch.tensor(values, device=TEST_DEVICE) for values in indices)
    tuples = tuple(values.to(torch.long) for values in tuples)
    actual = HistogramLoss(num_bins=8)(embeddings, labels_tensor, tuples, mat=matrix)
    expected = direct_histogram_loss(matrix, labels, indices)
    torch.testing.assert_close(actual.double(), expected, rtol=1e-7, atol=1e-7)
    actual_gradient = torch.autograd.grad(actual, matrix, allow_unused=True)[0]
    expected_gradient = torch.autograd.grad(expected, matrix)[0]
    if actual_gradient is None:
        actual_gradient = torch.zeros_like(matrix)
    torch.testing.assert_close(actual_gradient, expected_gradient, rtol=1e-7, atol=1e-7)
