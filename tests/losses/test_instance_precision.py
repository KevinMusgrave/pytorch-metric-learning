import math

import pytest
import torch
import torch.nn.functional as F

from pytorch_metric_learning.losses import InstanceLoss

from .. import TEST_DEVICE


def binary_reference(matrix, gamma):
    differences = torch.stack(
        (matrix[0, 1] - matrix[0, 0], matrix[1, 0] - matrix[1, 1])
    )
    return F.softplus(gamma * differences).mean()


def test_default_scale_preserves_small_losses_and_target_gradients():
    matrix = torch.tensor(
        [[1, 0.84375], [0.84375, 1]],
        dtype=torch.float16,
        device=TEST_DEVICE,
        requires_grad=True,
    )
    reference = matrix.detach().double().requires_grad_()
    embeddings = matrix.new_zeros((2, 3))
    labels = torch.arange(2, device=TEST_DEVICE)
    actual = InstanceLoss()(embeddings, labels, mat=matrix)
    expected = binary_reference(reference, 64)
    assert actual.dtype == torch.float32
    assert actual > 0
    torch.testing.assert_close(actual.double(), expected, rtol=1e-3, atol=0)
    actual_gradient = torch.autograd.grad(actual, matrix)[0]
    expected_gradient = torch.autograd.grad(expected, reference)[0]
    assert torch.all(actual_gradient.diagonal() < 0)
    torch.testing.assert_close(
        actual_gradient.double(), expected_gradient, rtol=2e-3, atol=0
    )


def test_default_scale_retains_representable_embedding_gradients():
    embeddings = torch.tensor(
        [[1, 0], [0.6875, math.sqrt(1 - 0.6875**2)]],
        dtype=torch.float16,
        device=TEST_DEVICE,
        requires_grad=True,
    )
    reference = embeddings.detach().double().requires_grad_()
    normalized = F.normalize(reference, dim=1)
    expected = binary_reference(normalized @ normalized.T, 64)
    actual = InstanceLoss()(embeddings, torch.arange(2, device=TEST_DEVICE))
    actual_gradient = torch.autograd.grad(actual, embeddings)[0]
    expected_gradient = torch.autograd.grad(expected, reference)[0].to(torch.float16)
    assert torch.count_nonzero(actual_gradient) == 3
    torch.testing.assert_close(actual_gradient, expected_gradient, rtol=0, atol=0)


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
@pytest.mark.parametrize("gamma", [100000, -100000])
def test_large_scale_preserves_equal_instance_loss_and_gradients(dtype, gamma):
    embeddings = torch.ones(2, 2, dtype=dtype, device=TEST_DEVICE, requires_grad=True)
    actual = InstanceLoss(gamma=gamma)(embeddings, torch.arange(2, device=TEST_DEVICE))
    expected_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    assert actual.dtype == expected_dtype
    torch.testing.assert_close(actual, actual.new_tensor(math.log(2)))
    gradient = torch.autograd.grad(actual, embeddings)[0]
    atol = torch.finfo(dtype).eps if dtype in (torch.float32, torch.float64) else 0
    torch.testing.assert_close(
        gradient, torch.zeros_like(embeddings), rtol=0, atol=atol
    )


def test_large_instance_terms_remain_finite_through_batch_reduction():
    matrix = torch.tensor(
        [[0, 1], [0, 1]], dtype=torch.float16, device=TEST_DEVICE, requires_grad=True
    )
    reference = matrix.detach().double().requires_grad_()
    actual = InstanceLoss(gamma=100000)(
        matrix.new_zeros((2, 3)), torch.arange(2, device=TEST_DEVICE), mat=matrix
    )
    expected = binary_reference(reference, 100000)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual.double(), expected, rtol=1e-6, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual, matrix)[0].double(),
        torch.autograd.grad(expected, reference)[0],
        rtol=1e-3,
        atol=0,
    )


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_instance_precision_preserves_label_ranking_and_matrix_gradient(dtype):
    matrix = torch.tensor(
        [[0.5, 0.25, 0.75], [0.125, 0.5, 0.25], [0.5, 0.375, 0.25]],
        dtype=dtype,
        device=TEST_DEVICE,
        requires_grad=True,
    )
    reference = matrix.detach().double().requires_grad_()
    labels = torch.tensor([9, -4, 9], device=TEST_DEVICE)
    targets = [1, 0, 1]
    expected = torch.stack(
        [
            torch.logsumexp(3 * reference[row], dim=0) - 3 * reference[row, target]
            for row, target in enumerate(targets)
        ]
    ).mean()
    actual = InstanceLoss(gamma=3)(matrix.new_zeros((3, 2)), labels, mat=matrix)
    torch.testing.assert_close(actual.double(), expected, rtol=2e-6, atol=1e-7)
    tolerance = (
        4e-3 if dtype == torch.bfloat16 else 1e-3 if dtype == torch.float16 else 2e-6
    )
    torch.testing.assert_close(
        torch.autograd.grad(actual, matrix)[0].double(),
        torch.autograd.grad(expected, reference)[0],
        rtol=tolerance,
        atol=1e-7,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_instance_autocast_retains_float32_loss(dtype):
    embeddings = torch.tensor(
        [[1, 0.5], [0.5, 1]], device=TEST_DEVICE, dtype=dtype, requires_grad=True
    )
    with torch.autocast(TEST_DEVICE.type, dtype=torch.bfloat16):
        actual = InstanceLoss(gamma=3)(embeddings, torch.arange(2, device=TEST_DEVICE))
    assert actual.dtype == torch.float32
    assert torch.isfinite(torch.autograd.grad(actual, embeddings)[0]).all()
