import pytest
import torch

from pytorch_metric_learning.losses import HistogramLoss

from .. import TEST_DEVICE


@pytest.mark.parametrize("value", [0.2 - 1e-8, 0.2 + 1e-8, 0.4, 1.0])
def test_double_density_keeps_mass_and_barycenter(value):
    similarities = torch.tensor(
        [value], device=TEST_DEVICE, dtype=torch.float64, requires_grad=True
    )
    density = HistogramLoss().compute_density(similarities)
    nodes = torch.arange(101, device=TEST_DEVICE, dtype=torch.float64) / 50 - 1
    torch.testing.assert_close(density.sum(), density.new_tensor(1), rtol=0, atol=2e-14)
    assert (density >= 0).all()
    mean = density @ nodes
    torch.testing.assert_close(mean, similarities[0], rtol=0, atol=2e-14)
    gradient = torch.autograd.grad(mean, similarities)[0]
    if value < 1:
        torch.testing.assert_close(
            gradient, torch.ones_like(gradient), rtol=0, atol=2e-14
        )
    else:
        assert torch.isfinite(gradient).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.float64])
def test_collapsed_embeddings_keep_unit_probability(dtype):
    embeddings = torch.tensor(
        [[1.0, 0.0]] * 4, device=TEST_DEVICE, dtype=dtype, requires_grad=True
    )
    labels = torch.tensor([0, 0, 1, 1], device=TEST_DEVICE)
    loss = HistogramLoss()(embeddings, labels)
    assert loss.dtype == dtype
    torch.testing.assert_close(loss, loss.new_tensor(1), rtol=0, atol=0)
    gradient = torch.autograd.grad(loss, embeddings)[0]
    torch.testing.assert_close(gradient, torch.zeros_like(gradient), rtol=0, atol=0)


@pytest.mark.parametrize("values", [(0.21, 0.19), (0.2 + 1e-8, 0.2 - 1e-8)])
def test_double_matrix_loss_matches_two_bin_value_and_gradients(values):
    positive, negative = (
        torch.tensor(value, device=TEST_DEVICE, dtype=torch.float64, requires_grad=True)
        for value in values
    )
    labels = torch.tensor([0, 0, 1], device=TEST_DEVICE)
    matrix = torch.where(labels[:, None] == labels[None, :], positive, negative)
    embeddings = torch.zeros(3, 2, device=TEST_DEVICE, dtype=torch.float64)
    loss = HistogramLoss()(embeddings, labels, mat=matrix)
    left = (0.22 - values[0]) / 0.02
    right = (values[1] - 0.18) / 0.02
    torch.testing.assert_close(loss, loss.new_tensor(left * right), rtol=0, atol=2e-13)
    positive_gradient, negative_gradient = torch.autograd.grad(
        loss, (positive, negative)
    )
    torch.testing.assert_close(
        positive_gradient, loss.new_tensor(-right / 0.02), rtol=0, atol=2e-11
    )
    torch.testing.assert_close(
        negative_gradient, loss.new_tensor(left / 0.02), rtol=0, atol=2e-11
    )


def test_half_precision_pair_counts_do_not_overflow_before_normalization():
    size = 365
    embeddings = torch.tensor(
        [[1.0, 0.0]] * size + [[0.0, 1.0]] * size,
        device=TEST_DEVICE,
        dtype=torch.float16,
        requires_grad=True,
    )
    first, second = torch.triu_indices(size, size, offset=1, device=TEST_DEVICE)
    anchors = torch.cat((first, first + size))
    positives = torch.cat((second, second + size))
    negatives = torch.where(anchors < size, size, 0)
    loss = HistogramLoss(4)(embeddings, indices_tuple=(anchors, positives, negatives))
    assert loss.dtype == torch.float16
    torch.testing.assert_close(loss, loss.new_tensor(0), rtol=0, atol=0)
    gradient = torch.autograd.grad(loss, embeddings)[0]
    assert torch.isfinite(gradient).all()
    torch.testing.assert_close(gradient, torch.zeros_like(gradient), rtol=0, atol=0)
