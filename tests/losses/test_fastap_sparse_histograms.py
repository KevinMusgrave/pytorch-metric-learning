import unittest
from collections import Counter

import torch

from pytorch_metric_learning.distances import LpDistance
from pytorch_metric_learning.losses import FastAPLoss

from .. import TEST_DEVICE, TEST_DTYPES

MATRIX_DTYPES = list(TEST_DTYPES)
if TEST_DEVICE.type == "cpu" and torch.bfloat16 not in MATRIX_DTYPES:
    MATRIX_DTYPES.append(torch.bfloat16)


def triangle_reference(matrix, labels, num_bins, power=2, indices=None):
    nodes = torch.linspace(
        0, 2**power, num_bins + 1, device=matrix.device, dtype=matrix.dtype
    )
    width = 2**power / num_bins
    counts = Counter(i for group in indices for i in group) if indices else None
    terms = []
    for query, label in enumerate(labels):
        positive = [
            j for j, value in enumerate(labels) if value == label and j != query
        ]
        negative = [j for j, value in enumerate(labels) if value != label]
        if not positive:
            continue
        pulses = torch.relu(1 - (matrix[query, :, None] - nodes).abs() / width)
        positive_mask = matrix.new_tensor([j in positive for j in range(len(labels))])
        negative_mask = matrix.new_tensor([j in negative for j in range(len(labels))])
        hist_positive = (pulses * positive_mask[:, None]).sum(dim=0)
        hist_negative = (pulses * negative_mask[:, None]).sum(dim=0)
        running_positive = hist_positive.cumsum(dim=0)
        running_total = (hist_positive + hist_negative).cumsum(dim=0)
        product = hist_positive * running_positive
        valid = (product > 0) & (running_total > 0)
        denominator = torch.where(valid, running_total, 1)
        precision = torch.where(valid, product / denominator, 0).sum() / len(positive)
        weight = counts[query] / max(counts.values()) if counts else 1
        terms.append((1 - precision) * weight)
    return torch.stack(terms).mean() if terms else matrix.sum() * 0


class TestFastAPSparseHistograms(unittest.TestCase):
    def test_matrix_values_gradients_and_miner_weights(self):
        labels = [0, 0, 1, 1, 2, 3]
        mined = [[0, 0, 2], [1, 1, 3], [0, 2], [2, 0]]
        for dtype in MATRIX_DTYPES:
            for bins in (20, 32, 35, 100):
                for power in (1, 2, 3):
                    for use_miner in (False, True):
                        with self.subTest(
                            dtype=dtype, bins=bins, power=power, miner=use_miner
                        ):
                            generator = torch.Generator().manual_seed(19)
                            matrix = (
                                (torch.rand(6, 6, generator=generator) * 2**power)
                                .to(device=TEST_DEVICE, dtype=dtype)
                                .requires_grad_()
                            )
                            reference = matrix.detach().cpu().double().requires_grad_()
                            indices = (
                                tuple(
                                    torch.tensor(x, device=TEST_DEVICE) for x in mined
                                )
                                if use_miner
                                else None
                            )
                            actual = FastAPLoss(bins, distance=LpDistance(power=power))(
                                torch.zeros(6, 2, device=TEST_DEVICE, dtype=dtype),
                                torch.tensor(labels, device=TEST_DEVICE),
                                indices,
                                mat=matrix,
                            )
                            expected = triangle_reference(
                                reference,
                                labels,
                                bins,
                                power,
                                mined if use_miner else None,
                            )
                            rtol = 5e-5 if dtype != torch.float64 else 1e-11
                            torch.testing.assert_close(
                                actual.cpu().double(), expected, rtol=rtol, atol=rtol
                            )
                            gradient = torch.autograd.grad(actual, matrix)[0]
                            reference_gradient = torch.autograd.grad(
                                expected, reference
                            )[0]
                            torch.testing.assert_close(
                                gradient.cpu().double(),
                                reference_gradient,
                                rtol=1e-2
                                if dtype in (torch.float16, torch.bfloat16)
                                else rtol,
                                atol=rtol,
                            )

    def test_original_triangle_subgradients_at_knots_and_support(self):
        for dtype in [dtype for dtype in TEST_DTYPES if dtype != torch.float16]:
            for bins in (33, 35, 100):
                with self.subTest(dtype=dtype, bins=bins):
                    nodes = torch.linspace(
                        0, 4, bins + 1, device=TEST_DEVICE, dtype=dtype
                    )
                    knots = nodes[
                        torch.tensor(
                            [0, 1, bins // 2, bins - 1, bins], device=TEST_DEVICE
                        )
                    ]
                    values = torch.cat(
                        [
                            knots,
                            torch.nextafter(
                                knots, torch.full_like(knots, float("inf"))
                            ),
                            torch.nextafter(
                                knots, torch.full_like(knots, -float("inf"))
                            ),
                            nodes.new_tensor(
                                [-4 / bins, -2 / bins, 4 + 2 / bins, 4 + 4 / bins]
                            ),
                        ]
                    )
                    matrix = values.repeat(len(values), 1).requires_grad_()
                    reference = matrix.detach().clone().requires_grad_()
                    labels = [i % 3 for i in range(len(values))]
                    actual = FastAPLoss(bins)(
                        torch.zeros(len(values), 2, device=TEST_DEVICE, dtype=dtype),
                        torch.tensor(labels, device=TEST_DEVICE),
                        mat=matrix,
                    )
                    expected = triangle_reference(reference, labels, bins)
                    tolerance = 1e-6 if dtype == torch.float32 else 1e-12
                    torch.testing.assert_close(
                        actual, expected, rtol=tolerance, atol=tolerance
                    )
                    gradient = torch.autograd.grad(actual, matrix)[0]
                    reference_gradient = torch.autograd.grad(expected, reference)[0]
                    torch.testing.assert_close(
                        gradient, reference_gradient, rtol=tolerance, atol=tolerance
                    )

    def test_embedding_values_and_gradients(self):
        for dtype in TEST_DTYPES:
            with self.subTest(dtype=dtype):
                generator = torch.Generator().manual_seed(8)
                embeddings = (
                    torch.randn(8, 4, generator=generator)
                    .to(device=TEST_DEVICE, dtype=dtype)
                    .requires_grad_()
                )
                reference = embeddings.detach().clone().requires_grad_()
                labels = [i // 2 for i in range(8)]
                actual = FastAPLoss(100)(
                    embeddings, torch.tensor(labels, device=TEST_DEVICE)
                )
                matrix = LpDistance(power=2)(reference)
                if dtype == torch.float16:
                    matrix = matrix.float()
                expected = triangle_reference(matrix, labels, 100)
                tolerance = (
                    1e-3
                    if dtype == torch.float16
                    else 1e-5
                    if dtype == torch.float32
                    else 1e-11
                )
                torch.testing.assert_close(
                    actual, expected, rtol=tolerance, atol=tolerance
                )
                gradient = torch.autograd.grad(actual, embeddings)[0]
                reference_gradient = torch.autograd.grad(expected, reference)[0]
                torch.testing.assert_close(
                    gradient,
                    reference_gradient,
                    rtol=tolerance,
                    atol=tolerance,
                )

    def test_nonfinite_matrix_entries_preserve_existing_propagation(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            for column in (0, 1, 2):
                with self.subTest(value=value, column=column):
                    matrix = torch.tensor(
                        [[0.0, 0.04, 0.1, 0.2]] * 4, device=TEST_DEVICE
                    )
                    matrix[0, column] = value
                    matrix.requires_grad_()
                    reference = matrix.detach().clone().requires_grad_()
                    labels = [0, 0, 1, 1]
                    actual = FastAPLoss(35)(
                        torch.zeros(4, 2, device=TEST_DEVICE),
                        torch.tensor(labels, device=TEST_DEVICE),
                        mat=matrix,
                    )
                    expected = triangle_reference(reference, labels, 35)
                    torch.testing.assert_close(actual, expected, equal_nan=True)
                    gradient = torch.autograd.grad(actual, matrix)[0]
                    reference_gradient = torch.autograd.grad(expected, reference)[0]
                    torch.testing.assert_close(
                        gradient, reference_gradient, equal_nan=True
                    )

    def test_empty_candidate_sets_keep_zero_loss_and_gradients(self):
        for dtype in TEST_DTYPES:
            for labels in ([], [0], [0, 1, 2, 3]):
                with self.subTest(dtype=dtype, labels=labels):
                    embeddings = torch.ones(
                        len(labels),
                        2,
                        dtype=dtype,
                        device=TEST_DEVICE,
                        requires_grad=True,
                    )
                    loss = FastAPLoss(100)(
                        embeddings,
                        torch.tensor(labels, dtype=torch.long, device=TEST_DEVICE),
                    )
                    gradient = torch.autograd.grad(loss, embeddings)[0]
                    self.assertEqual(loss.item(), 0)
                    torch.testing.assert_close(gradient, torch.zeros_like(gradient))
            embeddings = torch.ones(
                4, 2, dtype=dtype, device=TEST_DEVICE, requires_grad=True
            )
            empty = torch.empty(0, dtype=torch.long, device=TEST_DEVICE)
            loss = FastAPLoss(100)(
                embeddings,
                torch.tensor([0, 0, 1, 1], device=TEST_DEVICE),
                (empty, empty, empty, empty),
            )
            self.assertEqual(loss.item(), 0)
            torch.testing.assert_close(
                torch.autograd.grad(loss, embeddings)[0], torch.zeros_like(embeddings)
            )
