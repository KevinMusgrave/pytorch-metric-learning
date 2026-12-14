import unittest
from functools import partial

import torch

from pytorch_metric_learning.distances import CosineSimilarity, DotProductSimilarity
from pytorch_metric_learning.losses import TripletMarginLoss
from pytorch_metric_learning.miners import TripletMarginMiner
from pytorch_metric_learning.reducers import MeanReducer

from .. import TEST_DEVICE, TEST_DTYPES, helpers
from ..helpers import angle_to_coord
from .utils import get_triplet_embeddings_with_ref


class TestTripletMarginLoss(unittest.TestCase):
    def test_default_margin_agrees_with_default_miner(self):
        embeddings = torch.randn(32, 8, device=TEST_DEVICE)
        labels = torch.arange(4, device=TEST_DEVICE).repeat_interleave(8)
        triplets = TripletMarginMiner()(embeddings, labels)
        terms = TripletMarginLoss(reducer=MeanReducer()).loss_terms(
            embeddings, labels, triplets
        )
        self.assertTrue(torch.all(terms["loss"]["losses"] > 0))
        self.assertGreater(len(triplets[0]), 0)
        all_terms = TripletMarginLoss().loss_terms(embeddings, labels)
        self.assertEqual(
            int(torch.count_nonzero(all_terms["loss"]["losses"])), len(triplets[0])
        )

    def test_triplet_margin_loss(self):
        for dtype in TEST_DTYPES:
            embeddings = torch.randn(
                5,
                32,
                requires_grad=True,
                dtype=dtype,
            ).to(TEST_DEVICE)
            embeddings = torch.nn.functional.normalize(embeddings)
            labels = torch.tensor([0, 0, 1, 1, 2], dtype=torch.long).to(TEST_DEVICE)

            triplets = [
                (0, 1, 2),
                (0, 1, 3),
                (0, 1, 4),
                (1, 0, 2),
                (1, 0, 3),
                (1, 0, 4),
                (2, 3, 0),
                (2, 3, 1),
                (2, 3, 4),
                (3, 2, 0),
                (3, 2, 1),
                (3, 2, 4),
            ]

            self.helper(embeddings, labels, triplets, dtype)

    def test_triplet_margin_loss_with_ref(self):
        for dtype in TEST_DTYPES:
            (
                embeddings,
                labels,
                ref_emb,
                ref_labels,
                triplets,
            ) = get_triplet_embeddings_with_ref(dtype, TEST_DEVICE)
            self.helper(embeddings, labels, triplets, dtype, ref_emb, ref_labels)

    def helper(
        self, embeddings, labels, triplets, dtype, ref_emb=None, ref_labels=None
    ):
        margin = 0.2
        loss_funcA = TripletMarginLoss(margin=margin)
        loss_funcB = TripletMarginLoss(margin=margin, reducer=MeanReducer())
        loss_funcC = TripletMarginLoss(margin=margin, distance=CosineSimilarity())
        loss_funcD = TripletMarginLoss(
            margin=margin, reducer=MeanReducer(), distance=CosineSimilarity()
        )
        loss_funcE = TripletMarginLoss(margin=margin, smooth_loss=True)

        [lossA, lossB, lossC, lossD, lossE] = [
            x(embeddings, labels, ref_emb=ref_emb, ref_labels=ref_labels)
            for x in [loss_funcA, loss_funcB, loss_funcC, loss_funcD, loss_funcE]
        ]

        correct_loss = torch.zeros((), dtype=dtype, device=TEST_DEVICE)
        correct_loss_cosine = torch.zeros((), dtype=dtype, device=TEST_DEVICE)
        correct_smooth_loss = torch.zeros((), dtype=dtype, device=TEST_DEVICE)
        num_non_zero_triplets = 0
        num_non_zero_triplets_cosine = 0
        for a, p, n in triplets:
            anchor = embeddings[a]
            if ref_emb is not None:
                positive, negative = ref_emb[p], ref_emb[n]
            else:
                positive, negative = embeddings[p], embeddings[n]
            ap_dist = torch.sqrt(torch.sum((anchor - positive) ** 2))
            an_dist = torch.sqrt(torch.sum((anchor - negative) ** 2))
            curr_loss = torch.relu(ap_dist - an_dist + margin)
            curr_loss_cosine = torch.relu(
                torch.sum(anchor * negative) - torch.sum(anchor * positive) + margin
            )
            correct_smooth_loss += torch.nn.functional.softplus(
                ap_dist - an_dist + margin
            )
            if curr_loss > 0:
                num_non_zero_triplets += 1
            if curr_loss_cosine > 0:
                num_non_zero_triplets_cosine += 1
            correct_loss += curr_loss
            correct_loss_cosine += curr_loss_cosine
        rtol = helpers.rtol(dtype)
        self.assertTrue(
            torch.isclose(lossA, correct_loss / num_non_zero_triplets, rtol=rtol)
        )
        self.assertTrue(torch.isclose(lossB, correct_loss / len(triplets), rtol=rtol))
        self.assertTrue(
            torch.isclose(
                lossC, correct_loss_cosine / num_non_zero_triplets_cosine, rtol=rtol
            )
        )
        self.assertTrue(
            torch.isclose(lossD, correct_loss_cosine / len(triplets), rtol=rtol)
        )
        self.assertTrue(
            torch.isclose(lossE, correct_smooth_loss / len(triplets), rtol=rtol)
        )

    def test_with_no_valid_triplets(self):
        loss_funcA = TripletMarginLoss(margin=0.2)
        loss_funcB = TripletMarginLoss(margin=0.2, reducer=MeanReducer())
        for dtype in TEST_DTYPES:
            embedding_angles = [0, 20, 40, 60, 80]
            embeddings = torch.tensor(
                [angle_to_coord(a) for a in embedding_angles],
                requires_grad=True,
                dtype=dtype,
            ).to(TEST_DEVICE)
            labels = torch.tensor([0, 1, 2, 3, 4], dtype=torch.long).to(TEST_DEVICE)
            lossA = loss_funcA(embeddings, labels)
            lossB = loss_funcB(embeddings, labels)
            self.assertEqual(lossA, 0)
            self.assertEqual(lossB, 0)

    def test_backward(self):
        labels = torch.tensor([0, 0, 1, 1, 2], device=TEST_DEVICE)
        coordinates = torch.tensor([angle_to_coord(a) for a in [0, 20, 40, 60, 80]])
        cases = (
            (TripletMarginLoss(margin=0.2), {"margin": 0.2}),
            (
                TripletMarginLoss(margin=0.2, reducer=MeanReducer()),
                {"margin": 0.2, "nonzero_mean": False},
            ),
            (
                TripletMarginLoss(smooth_loss=True),
                {"margin": 0.2, "smooth": True, "nonzero_mean": False},
            ),
        )
        for loss_func, options in cases:
            for dtype in TEST_DTYPES:
                with self.subTest(options=options, dtype=dtype):
                    loss = helpers.assert_matches_float64(
                        partial(loss_func, labels=labels),
                        partial(triplet_reference, labels=labels, **options),
                        [coordinates],
                        dtype,
                    )
                    self.assertGreater(loss.item(), 0)

    def test_swap_uses_closer_positive_negative_distance(self):
        torch.manual_seed(11)
        labels = torch.tensor([0, 0, 1, 1, 2, 0], device=TEST_DEVICE)
        embeddings = torch.randn(6, 3)
        reference_embeddings = torch.randn(7, 3)
        ref_labels = torch.tensor([0, 1, 2, 0, 1, 2, 1], device=TEST_DEVICE)
        loss_func = TripletMarginLoss(margin=0.3, swap=True)
        for dtype in TEST_DTYPES:
            with self.subTest(dtype=dtype, ref=False):
                swapped = helpers.assert_matches_float64(
                    lambda x: loss_func(x, labels),
                    lambda x: triplet_reference(x, labels, margin=0.3, swap=True),
                    [embeddings],
                    dtype,
                )
                plain = triplet_reference(
                    embeddings.to(TEST_DEVICE, torch.float64), labels, margin=0.3
                )
                self.assertNotAlmostEqual(swapped.item(), plain.item(), places=3)
            with self.subTest(dtype=dtype, ref=True):
                helpers.assert_matches_float64(
                    lambda x, r: loss_func(x, labels, ref_emb=r, ref_labels=ref_labels),
                    lambda x, r: triplet_reference(
                        x, labels, margin=0.3, swap=True, ref=r, ref_labels=ref_labels
                    ),
                    [embeddings, reference_embeddings],
                    dtype,
                )


class TestDenseTripletSwap(unittest.TestCase):
    def test_values_and_gradients_with_dense_triplets(self):
        torch.manual_seed(37)
        embeddings = torch.randn(12, 8)[:, ::2]
        references = torch.randn(16, 8)[:, ::2]
        labels = torch.arange(12, device=TEST_DEVICE) // 4
        ref_labels = torch.arange(16, device=TEST_DEVICE) % 3
        for dtype in TEST_DTYPES:
            for smooth in (False, True):
                loss_func = TripletMarginLoss(swap=True, smooth_loss=smooth)
                options = {"margin": 0.2, "swap": True, "smooth": smooth}
                for separate in (False, True):
                    with self.subTest(dtype=dtype, smooth=smooth, separate=separate):
                        if separate:
                            helpers.assert_matches_float64(
                                lambda x, r, objective=loss_func: objective(
                                    x, labels, ref_emb=r, ref_labels=ref_labels
                                ),
                                lambda x, r, settings=options: triplet_reference(
                                    x, labels, ref=r, ref_labels=ref_labels, **settings
                                ),
                                [embeddings, references],
                                dtype,
                            )
                        else:
                            helpers.assert_matches_float64(
                                partial(loss_func, labels=labels),
                                partial(triplet_reference, labels=labels, **options),
                                [embeddings],
                                dtype,
                            )

    def test_repeated_mined_pairs_keep_weights_and_distance_gradients(self):
        torch.manual_seed(38)
        distance = _ScaledCosine().to(TEST_DEVICE, torch.float64)
        loss_func = TripletMarginLoss(
            swap=True, smooth_loss=True, distance=distance, reducer=MeanReducer()
        )
        embeddings = torch.randn(
            8, 5, device=TEST_DEVICE, dtype=torch.float64, requires_grad=True
        )
        references = torch.randn(
            6, 5, device=TEST_DEVICE, dtype=torch.float64, requires_grad=True
        )
        positions = torch.arange(75, device=TEST_DEVICE, dtype=torch.int32)
        triplets = (positions % 8, positions % 6, (positions + 1) % 6)
        actual = loss_func(embeddings, indices_tuple=triplets, ref_emb=references)
        actual.backward()

        exact = embeddings.detach().clone().requires_grad_()
        exact_ref = references.detach().clone().requires_grad_()
        scale = distance.scale.detach().clone().requires_grad_()
        query = torch.nn.functional.normalize(exact, dim=1)
        reference = torch.nn.functional.normalize(exact_ref, dim=1)
        terms = []
        for a, p, n in zip(*[x.tolist() for x in triplets], strict=True):
            ap = torch.dot(query[a], reference[p]) * scale
            an = torch.dot(query[a], reference[n]) * scale
            pn = torch.dot(reference[p], reference[n]) * scale
            terms.append(torch.nn.functional.softplus(torch.maximum(an, pn) - ap + 0.2))
        expected = torch.stack(terms).mean()
        expected.backward()
        torch.testing.assert_close(actual, expected)
        for left, right in (
            (embeddings, exact),
            (references, exact_ref),
            (distance.scale, scale),
        ):
            torch.testing.assert_close(left.grad, right.grad)

    def test_dense_swap_does_not_retain_triplet_by_dimension_buffers(self):
        torch.manual_seed(39)
        embeddings = torch.randn(32, 16, device=TEST_DEVICE, requires_grad=True)
        labels = torch.arange(32, device=TEST_DEVICE) // 8
        saved_sizes = []

        def pack(tensor):
            if tensor.is_floating_point():
                saved_sizes.append(tensor.numel())
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
            loss = TripletMarginLoss(swap=True)(embeddings, labels)
            loss.backward()
        self.assertTrue(torch.isfinite(loss))
        assert embeddings.grad is not None
        self.assertTrue(torch.isfinite(embeddings.grad).all())
        self.assertLessEqual(
            max(saved_sizes), len(embeddings) ** 2 * embeddings.shape[1]
        )

    def test_dense_similarity_values_and_gradients(self):
        torch.manual_seed(40)
        triplets = (
            torch.arange(75, device=TEST_DEVICE, dtype=torch.int32) % 8,
            torch.arange(75, device=TEST_DEVICE, dtype=torch.int32) % 6,
            (torch.arange(75, device=TEST_DEVICE, dtype=torch.int32) + 1) % 6,
        )
        for distance in (
            CosineSimilarity(),
            DotProductSimilarity(),
            DotProductSimilarity(normalize_embeddings=True, power=2),
        ):
            for dtype in (torch.float32, torch.float64):
                with self.subTest(distance=distance, dtype=dtype):
                    embeddings = torch.randn(8, 5)
                    references = torch.randn(6, 5)
                    loss_func = TripletMarginLoss(
                        swap=True,
                        smooth_loss=True,
                        distance=distance,
                        reducer=MeanReducer(),
                    )

                    def expected(query, reference, distance=distance):
                        if distance.normalize_embeddings:
                            query = torch.nn.functional.normalize(query, dim=1)
                            reference = torch.nn.functional.normalize(reference, dim=1)
                        terms = []
                        for a, p, n in zip(
                            *[x.tolist() for x in triplets], strict=True
                        ):
                            ap = torch.dot(query[a], reference[p]) ** distance.power
                            an = torch.dot(query[a], reference[n]) ** distance.power
                            pn = torch.dot(reference[p], reference[n]) ** distance.power
                            terms.append(
                                torch.nn.functional.softplus(
                                    torch.maximum(an, pn) - ap + 0.2
                                )
                            )
                        return torch.stack(terms).mean()

                    helpers.assert_matches_float64(
                        lambda x, r, objective=loss_func: objective(
                            x, indices_tuple=triplets, ref_emb=r
                        ),
                        expected,
                        [embeddings, references],
                        dtype,
                    )

    def test_custom_low_precision_distance_preserves_repeated_swap_gradients(self):
        triplets = (
            torch.zeros(4096, dtype=torch.long),
            torch.zeros(4096, dtype=torch.long),
            torch.ones(4096, dtype=torch.long),
        )
        for autocast in (False, True):
            with self.subTest(autocast=autocast):
                embeddings = torch.tensor([[1.0, 0.0]], requires_grad=True)
                references = torch.tensor(
                    [[0.0, 1.0], [0.1, 0.995]], requires_grad=True
                )
                distance = _ProjectedCosine(
                    torch.float32 if autocast else torch.bfloat16
                )
                loss_func = TripletMarginLoss(
                    swap=True,
                    smooth_loss=True,
                    distance=distance,
                    reducer=MeanReducer(),
                )
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
                    actual = loss_func(
                        embeddings, indices_tuple=triplets, ref_emb=references
                    )
                actual.backward()

                exact = embeddings.detach().double().requires_grad_()
                exact_ref = references.detach().double().requires_grad_()
                weight = torch.eye(2, dtype=torch.float64, requires_grad=True)

                def unit_projection(value, weight=weight):
                    projected = value @ weight.T
                    return projected / torch.sqrt(
                        (projected**2).sum(dim=1, keepdim=True)
                    )

                query = unit_projection(exact)[0]
                positive, negative = unit_projection(exact_ref)
                expected = torch.nn.functional.softplus(
                    torch.maximum(query @ negative, positive @ negative)
                    - query @ positive
                    + 0.2
                )
                expected.backward()
                torch.testing.assert_close(
                    actual.double(), expected, rtol=0.03, atol=5e-4
                )
                assert references.grad is not None
                assert exact_ref.grad is not None
                assert distance.projection.weight.grad is not None
                assert weight.grad is not None
                for value, reference in (
                    (references.grad[1], exact_ref.grad[1]),
                    (distance.projection.weight.grad[0, 0], weight.grad[0, 0]),
                ):
                    torch.testing.assert_close(
                        value.double(), reference, rtol=0.03, atol=5e-4
                    )


class _ScaledCosine(CosineSimilarity):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.25))

    def compute_mat(self, query_emb, ref_emb):
        return super().compute_mat(query_emb, ref_emb) * self.scale

    def pairwise_distance(self, query_emb, ref_emb):
        return super().pairwise_distance(query_emb, ref_emb) * self.scale


class _ProjectedCosine(CosineSimilarity):
    def __init__(self, dtype):
        super().__init__()
        self.projection = torch.nn.Linear(2, 2, bias=False, dtype=dtype)
        with torch.no_grad():
            self.projection.weight.copy_(torch.eye(2))

    def project(self, value):
        value = self.projection(value.to(self.projection.weight.dtype))
        return torch.nn.functional.normalize(value, dim=1)

    def compute_mat(self, query_emb, ref_emb):
        return self.project(query_emb) @ self.project(ref_emb).T

    def pairwise_distance(self, query_emb, ref_emb):
        return (self.project(query_emb) * self.project(ref_emb)).sum(dim=1)


def triplet_reference(
    embeddings,
    labels,
    margin,
    swap=False,
    smooth=False,
    nonzero_mean=True,
    ref=None,
    ref_labels=None,
):
    x = torch.nn.functional.normalize(embeddings, dim=1)
    r = x if ref is None else torch.nn.functional.normalize(ref, dim=1)
    r_labels = labels if ref_labels is None else ref_labels

    def distance(u, v):
        return torch.sqrt(torch.sum((u - v) ** 2))

    losses = []
    for a in range(len(x)):
        for p in range(len(r)):
            if r_labels[p] != labels[a] or (ref is None and p == a):
                continue
            for n in range(len(r)):
                if r_labels[n] == labels[a]:
                    continue
                an = distance(x[a], r[n])
                if swap:
                    an = torch.minimum(an, distance(r[p], r[n]))
                violation = distance(x[a], r[p]) - an + margin
                losses.append(
                    torch.nn.functional.softplus(violation)
                    if smooth
                    else torch.relu(violation)
                )
    stacked = torch.stack(losses)
    if nonzero_mean:
        return stacked.sum() / (stacked > 0).sum()
    return stacked.mean()
