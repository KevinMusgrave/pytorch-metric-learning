import unittest

import pytest
import torch

from pytorch_metric_learning.distances import (
    CosineSimilarity,
    DotProductSimilarity,
    LpDistance,
)
from pytorch_metric_learning.losses import ArcFaceLoss, NormalizedSoftmaxLoss
from pytorch_metric_learning.regularizers import RegularFaceRegularizer
from pytorch_metric_learning.utils import _common as c_f

from .. import TEST_DEVICE, TEST_DTYPES, helpers


class TestRegularFaceRegularizer(unittest.TestCase):
    def test_regular_face_regularizer(self):
        temperature = 0.1
        num_classes = 10
        embedding_size = 512
        reg_weight = 0.1
        for dtype in TEST_DTYPES:
            loss_func = NormalizedSoftmaxLoss(
                temperature=temperature,
                num_classes=num_classes,
                embedding_size=embedding_size,
                weight_regularizer=RegularFaceRegularizer(),
                weight_reg_weight=reg_weight,
            ).to(TEST_DEVICE, dtype)

            embeddings = torch.nn.functional.normalize(
                torch.randn((180, embedding_size), requires_grad=True)
                .type(dtype)
                .to(TEST_DEVICE)
            )
            labels = torch.randint(low=0, high=10, size=(180,)).to(TEST_DEVICE)

            loss = loss_func(embeddings, labels)
            loss.backward()

            weights = torch.nn.functional.normalize(loss_func.weight, p=2, dim=1).t()
            logits = torch.matmul(embeddings, weights)
            correct_class_loss = torch.nn.functional.cross_entropy(
                logits.to(c_f.accumulation_dtype(dtype)) / temperature, labels
            )

            weight_cos_matrix = torch.matmul(weights.t(), weights)
            weight_cos_matrix.fill_diagonal_(c_f.neg_inf(dtype))
            correct_reg_loss = 0
            for i in range(num_classes):
                correct_reg_loss += torch.max(weight_cos_matrix[i])
            correct_reg_loss /= num_classes

            correct_total_loss = correct_class_loss + (correct_reg_loss * reg_weight)
            rtol = helpers.rtol(dtype)
            self.assertTrue(torch.isclose(loss, correct_total_loss, rtol=rtol))

    def test_distance_must_be_a_similarity(self):
        with self.assertRaises(TypeError):
            RegularFaceRegularizer(distance=LpDistance())


@pytest.mark.parametrize("dtype", TEST_DTYPES)
@pytest.mark.parametrize("size", [0, 1])
@pytest.mark.parametrize("distance_type", [CosineSimilarity, DotProductSimilarity])
def test_regular_face_without_other_centers_has_zero_loss(dtype, size, distance_type):
    centers = torch.tensor([[2.0, 3.0]], dtype=dtype, device=TEST_DEVICE)[
        :size
    ].requires_grad_()
    result = RegularFaceRegularizer(distance=distance_type())(centers)
    torch.testing.assert_close(result, centers.new_zeros(()))
    result.backward()
    torch.testing.assert_close(centers.grad, torch.zeros_like(centers))


@pytest.mark.parametrize("dtype", TEST_DTYPES)
def test_regular_face_two_centers_keeps_negative_similarity(dtype):
    centers = torch.tensor(
        [[1.0, 0.0], [-1.0, 0.0]], dtype=dtype, device=TEST_DEVICE, requires_grad=True
    )
    result = RegularFaceRegularizer()(centers)
    torch.testing.assert_close(result, centers.new_tensor(-1.0))
    result.backward()
    torch.testing.assert_close(centers.grad, torch.zeros_like(centers))


def _separated_centers():
    angles = torch.tensor([0.0, 40.0, 110.0, 200.0, 310.0], dtype=torch.float64)
    norms = torch.tensor([1.0, 2.0, 0.5, 3.0, 1.5], dtype=torch.float64)
    radians = torch.deg2rad(angles)
    return torch.stack((radians.cos(), radians.sin()), dim=1) * norms.unsqueeze(1)


def _nearest_center_similarity(centers):
    total = 0
    for i, center in enumerate(centers):
        others = torch.cat((centers[:i], centers[i + 1 :]))
        dots = others @ center
        total = total + (dots / (others.norm(dim=1) * center.norm())).max()
    return total / len(centers)


@pytest.mark.parametrize("dtype", helpers.LOW_PRECISION)
@pytest.mark.parametrize(
    "distance",
    [CosineSimilarity(), DotProductSimilarity(normalize_embeddings=True)],
    ids=["cosine", "normalized_dot"],
)
def test_regular_face_matches_float64_under_autocast(dtype, distance):
    centers = _separated_centers()
    expected_input = centers.clone().requires_grad_()
    expected = _nearest_center_similarity(expected_input)
    expected.backward()
    actual_input = centers.float().to(TEST_DEVICE).requires_grad_()
    with torch.autocast(TEST_DEVICE.type, dtype=dtype):
        actual = RegularFaceRegularizer(distance=distance)(actual_input)
    actual.backward()
    tolerance = 4 * torch.finfo(dtype).eps
    torch.testing.assert_close(
        actual.double().cpu(), expected, rtol=tolerance, atol=tolerance
    )
    torch.testing.assert_close(
        actual_input.grad.double().cpu(),
        expected_input.grad,
        rtol=tolerance,
        atol=tolerance,
    )


@pytest.mark.parametrize("dtype", helpers.LOW_PRECISION)
def test_regular_face_weight_regularizer_trains_under_autocast(dtype):
    centers = _separated_centers()
    embeddings = centers.flip(0).float().to(TEST_DEVICE)
    labels = torch.arange(len(centers), device=TEST_DEVICE)
    gradients, values = [], []
    for regularizer in (None, RegularFaceRegularizer()):
        loss_func = ArcFaceLoss(
            num_classes=len(centers),
            embedding_size=2,
            scale=4,
            weight_regularizer=regularizer,
            weight_reg_weight=0.5,
            weight_init_func=lambda weight: weight.data.copy_(centers),
        ).to(TEST_DEVICE)
        with torch.autocast(TEST_DEVICE.type, dtype=dtype):
            loss = loss_func(embeddings, labels)
        (gradient,) = torch.autograd.grad(loss, loss_func.weight)
        values.append(loss.detach().double().cpu())
        gradients.append(gradient.double().cpu())
    reference = centers.clone().requires_grad_()
    penalty = 0.5 * _nearest_center_similarity(reference)
    penalty.backward()
    tolerance = 4 * torch.finfo(dtype).eps
    torch.testing.assert_close(
        values[1] - values[0], penalty.detach(), rtol=tolerance, atol=tolerance
    )
    torch.testing.assert_close(
        gradients[1] - gradients[0], reference.grad, rtol=tolerance, atol=tolerance
    )
