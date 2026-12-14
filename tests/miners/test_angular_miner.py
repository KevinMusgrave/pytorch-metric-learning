import unittest

import numpy as np
import torch

from pytorch_metric_learning.miners import AngularMiner
from pytorch_metric_learning.types import TripletIndices

from .. import TEST_DEVICE, TEST_DTYPES, helpers


def anchor_positive_negative_triplets(labels):
    num_points = len(labels)
    for i in range(num_points):
        for j in range(num_points):
            if j == i or labels[j] != labels[i]:
                continue
            for k in range(num_points):
                if k not in (i, j) and labels[k] != labels[j]:
                    yield i, j, k


def triplet_angles(embeddings, labels):
    embeddings = torch.nn.functional.normalize(embeddings.detach().double(), dim=1)
    angles = []
    for i, j, k in anchor_positive_negative_triplets(labels):
        anchor, positive, negative = embeddings[i], embeddings[j], embeddings[k]
        center = (anchor + positive) / 2
        ap_dist = torch.linalg.vector_norm(anchor - positive)
        nc_dist = torch.linalg.vector_norm(center - negative)
        angles.append((i, j, k, torch.atan(ap_dist / (2 * nc_dist))))
    return angles


class TestAngularMiner(unittest.TestCase):
    def test_strided_cpu_batches_match_triplet_normalization(self):
        device = torch.device("cpu")
        labels = torch.arange(13, device=device) % 4
        cases = ((3, 28.47517476299905), (17, 27.10389305126122))
        for dtype in TEST_DTYPES:
            for dimension, alpha in cases:
                generator = torch.Generator().manual_seed(39)
                strided = (
                    torch.randn(dimension, 13, generator=generator).to(device, dtype).T
                )
                contiguous = strided.contiguous()
                for query, reference in (
                    (strided, None),
                    (strided, strided),
                    (strided, contiguous),
                    (contiguous, strided),
                ):
                    with self.subTest(
                        dtype=dtype,
                        dimension=dimension,
                        query_stride=query.stride(),
                        reference_stride=None
                        if reference is None
                        else reference.stride(),
                    ):
                        chosen = [
                            (a, p, n)
                            for a in range(len(labels))
                            for p in range(len(labels))
                            if a % 4 == p % 4 and (reference is not None or a != p)
                            for n in range(len(labels))
                            if a % 4 != n % 4
                        ]
                        indices = torch.tensor(chosen, device=device).T
                        a, p, n = indices
                        miner = AngularMiner(alpha)
                        ref = query if reference is None else reference
                        anchors = miner.distance.normalize(query[a])
                        positives = miner.distance.normalize(ref[p])
                        negatives = miner.distance.normalize(ref[n])
                        ap = torch.linalg.vector_norm(anchors - positives, dim=1)
                        nc = torch.linalg.vector_norm(
                            negatives - (anchors + positives) / 2, dim=1
                        )
                        keep = torch.atan(ap / (2 * nc)) > np.radians(alpha)
                        expected = indices[:, keep].T.tolist()
                        output = miner(
                            query,
                            labels,
                            ref_emb=reference,
                            ref_labels=None if reference is None else labels,
                        )
                        actual = torch.stack(output, dim=1).tolist()
                        self.assertEqual(actual, expected)

    def test_reference_sets_and_restricted_triplets_match_scalar_angles(self):
        for dtype in TEST_DTYPES:
            generator = torch.Generator().manual_seed(13)
            queries = torch.randn(6, 4, generator=generator).to(TEST_DEVICE, dtype)
            labels = [0, 0, 1, 1, 2, 2]
            label_tensor = torch.tensor(labels, device=TEST_DEVICE)
            separate = torch.randn(8, 4, generator=generator).to(TEST_DEVICE, dtype)
            epsilon = max(1e-12, torch.finfo(dtype).tiny)
            for reference_mode in ("shared", "separate", "same-object"):
                reference = separate if reference_mode == "separate" else queries
                ref_labels = [*labels, 0, 1] if reference_mode == "separate" else labels
                normalized_queries = torch.nn.functional.normalize(
                    queries.to(device="cpu", dtype=torch.float64), dim=1, eps=epsilon
                )
                normalized_reference = torch.nn.functional.normalize(
                    reference.to(device="cpu", dtype=torch.float64), dim=1, eps=epsilon
                )
                candidates = [
                    (a, p, n)
                    for a, label in enumerate(labels)
                    for p, positive_label in enumerate(ref_labels)
                    if label == positive_label
                    and (reference_mode != "shared" or a != p)
                    for n, negative_label in enumerate(ref_labels)
                    if label != negative_label
                ]
                selections = {
                    "all": candidates,
                    "one": candidates[:1],
                    "repeated": candidates[:5][::-1] + candidates[:3],
                    "empty": [],
                }
                for selection, chosen in selections.items():
                    for alpha in (20, 60):
                        with self.subTest(
                            dtype=dtype,
                            reference=reference_mode,
                            selection=selection,
                            alpha=alpha,
                        ):
                            expected = []
                            for a, p, n in chosen:
                                anchor = normalized_queries[a]
                                positive, negative = (
                                    normalized_reference[p],
                                    normalized_reference[n],
                                )
                                ap = torch.linalg.vector_norm(anchor - positive)
                                nc = torch.linalg.vector_norm(
                                    negative - (anchor + positive) / 2
                                )
                                if torch.atan(ap / (2 * nc)) > np.radians(alpha):
                                    expected.append((a, p, n))
                            indices = (
                                None
                                if selection == "all"
                                else TripletIndices(
                                    *(
                                        torch.tensor(
                                            [triplet[i] for triplet in chosen],
                                            device=TEST_DEVICE,
                                            dtype=torch.long,
                                        )
                                        for i in range(3)
                                    )
                                )
                            )
                            output = AngularMiner(alpha)(
                                queries,
                                label_tensor,
                                indices,
                                ref_emb=None
                                if reference_mode == "shared"
                                else reference,
                                ref_labels=None
                                if reference_mode == "shared"
                                else torch.tensor(ref_labels, device=TEST_DEVICE),
                            )
                            actual = list(
                                zip(*(index.tolist() for index in output), strict=True)
                            )
                            self.assertEqual(actual, expected)

    def test_angular_miner(self):
        for dtype in TEST_DTYPES:
            embeddings = helpers.planar_embeddings(range(16), dtype)
            labels = torch.randint(low=0, high=2, size=(16,)).to(TEST_DEVICE)
            angles = triplet_angles(embeddings, labels)

            for angle_in_degrees in range(0, 70, 10):
                miner = AngularMiner(angle_in_degrees)
                angle_in_radians = np.radians(angle_in_degrees)
                correct_triplets = {
                    (i, j, k) for i, j, k, angle in angles if angle > angle_in_radians
                }
                a1, p1, n1 = miner(embeddings, labels)
                mined_triplets = {
                    (a.item(), p.item(), n.item())
                    for a, p, n in zip(a1, p1, n1, strict=True)
                }
                self.assertTrue(mined_triplets == correct_triplets)

    def test_empty_output(self):
        for dtype in TEST_DTYPES:
            miner = AngularMiner(35)
            batch_size = 32
            embeddings = torch.randn(batch_size, 64).to(TEST_DEVICE).type(dtype)
            labels = torch.arange(batch_size).to(TEST_DEVICE)
            a, p, n = miner(embeddings, labels)
            self.assertTrue(len(a) == 0)
            self.assertTrue(len(p) == 0)
            self.assertTrue(len(n) == 0)
