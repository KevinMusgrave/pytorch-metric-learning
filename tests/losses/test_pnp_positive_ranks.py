import pytest
import torch

from pytorch_metric_learning.losses import PNPLoss

from .. import TEST_DEVICE


def matrix_reference(matrix, labels, variant):
    query_losses = []
    for query, label in enumerate(labels):
        positives = [i for i, value in enumerate(labels) if value == label]
        if len(positives) == 1:
            continue
        negatives = [i for i, value in enumerate(labels) if value != label]
        ranks = torch.stack(
            [
                torch.sigmoid(
                    (matrix[query, negatives] - matrix[query, positive]) / 0.2
                ).sum()
                for positive in positives
            ]
        )
        if variant == "Ds":
            penalties = torch.log(1 + ranks)
        elif variant == "Dq":
            penalties = 1 - (1 + ranks).pow(-4)
        elif variant == "Iu":
            penalties = (1 + ranks) * torch.log(1 + ranks)
        elif variant == "Ib":
            penalties = (2 * ranks - torch.log(1 + 2 * ranks)) / 4
        else:
            penalties = ranks
        query_losses.append(penalties.mean())
    return torch.stack(query_losses).mean()


@pytest.mark.parametrize("variant", ["O", "Ds", "Dq", "Iu", "Ib"])
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_matrix_values_and_gradients_with_unequal_classes(variant, dtype):
    labels = [-3, 2, -3, 8, 2, -3, 21]
    generator = torch.Generator().manual_seed(49)
    matrix = torch.rand(7, 7, generator=generator, dtype=torch.float64)
    matrix = matrix.to(device=TEST_DEVICE, dtype=dtype).requires_grad_()
    expected_matrix = matrix.detach().double().requires_grad_()
    embeddings = torch.zeros(7, 3, device=TEST_DEVICE, dtype=dtype)
    actual = PNPLoss(variant=variant, b=2, alpha=4, anneal=0.2)(
        embeddings, torch.tensor(labels, device=TEST_DEVICE), mat=matrix
    )
    expected = matrix_reference(expected_matrix, labels, variant)
    actual_gradient = torch.autograd.grad(actual, matrix)[0]
    expected_gradient = torch.autograd.grad(expected, expected_matrix)[0]
    tolerance = {
        torch.float16: 2e-3,
        torch.bfloat16: 1e-2,
        torch.float32: 2e-6,
        torch.float64: 2e-12,
    }[dtype]
    torch.testing.assert_close(
        actual.double(), expected, atol=tolerance, rtol=tolerance
    )
    torch.testing.assert_close(
        actual_gradient.double(),
        expected_gradient,
        atol=tolerance,
        rtol=tolerance,
    )
    torch.testing.assert_close(
        actual_gradient[[3, 6]], torch.zeros_like(actual_gradient[[3, 6]])
    )
