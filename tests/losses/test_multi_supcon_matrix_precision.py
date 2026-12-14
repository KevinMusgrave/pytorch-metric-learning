import math

import pytest
import torch
import torch.nn.functional as F

from pytorch_metric_learning import distances, losses, reducers
from pytorch_metric_learning.types import PairIndices

from .. import TEST_DEVICE, TEST_DTYPES


def matrix_reference(mat, labels, references, pairs, temperature, inverted):
    pos = set(zip(pairs.pos_anchors.tolist(), pairs.positives.tolist(), strict=True))
    neg = set(zip(pairs.neg_anchors.tolist(), pairs.negatives.tolist(), strict=True))
    query_sets = [
        {i for i, value in enumerate(row) if value} for row in labels.tolist()
    ]
    ref_sets = [
        {i for i, value in enumerate(row) if value} for row in references.tolist()
    ]
    rows = []
    for anchor in range(len(labels)):
        positive = sorted(j for i, j in pos if i == anchor)
        if not positive:
            continue
        compared = sorted({j for i, j in pos | neg if i == anchor})
        logits = mat[anchor, compared] * (1 if inverted else -1) / temperature
        log_probability = F.log_softmax(logits, dim=0)
        terms = []
        for index in positive:
            first, second = query_sets[anchor], ref_sets[index]
            overlap = len(first & second) / len(first | second) if first | second else 1
            terms.append(-overlap * log_probability[compared.index(index)])
        rows.append(torch.stack(terms).mean())
    return torch.stack(rows).mean()


@pytest.mark.parametrize("embedding_dtype", [*TEST_DTYPES, torch.bfloat16])
@pytest.mark.parametrize("offset", [0.0, 1e8])
@pytest.mark.parametrize("separate_reference", [False, True])
@pytest.mark.parametrize("supplied_pairs", [False, True])
@pytest.mark.parametrize("inverted", [False, True])
def test_multisupcon_preserves_double_matrix_values_and_gradients(
    embedding_dtype, offset, separate_reference, supplied_pairs, inverted
):
    labels = torch.tensor(
        [[1, 1, 0], [1, 0, 0], [0, 0, 1], [0, 0, 1]],
        dtype=torch.bool,
        device=TEST_DEVICE,
    )
    references = (
        torch.tensor(
            [[1, 1, 0], [1, 0, 0], [0, 0, 1], [0, 1, 1], [0, 0, 0]],
            dtype=torch.bool,
            device=TEST_DEVICE,
        )
        if separate_reference
        else labels
    )
    embeddings = torch.ones(4, 2, dtype=embedding_dtype, device=TEST_DEVICE)
    reference_embeddings = (
        torch.ones(5, 2, dtype=embedding_dtype, device=TEST_DEVICE)
        if separate_reference
        else None
    )
    distance = (
        distances.DotProductSimilarity(normalize_embeddings=False)
        if inverted
        else distances.LpDistance(normalize_embeddings=False)
    )
    loss = losses.MultiSupConLoss(
        temperature=0.7,
        threshold=0.5,
        distance=distance,
        reducer=reducers.MeanReducer(),
    )
    pairs = loss.pair_indices(labels, references if separate_reference else None)
    if supplied_pairs:
        pairs = PairIndices(
            *(
                torch.tensor(x, device=TEST_DEVICE)
                for x in ([0, 2], [1, 3], [0, 2], [2, 0])
            )
        )
    matrix = (
        torch.arange(
            4 * len(references), dtype=torch.float64, device=TEST_DEVICE
        ).reshape(4, -1)
        % 7
    ) / 10 + offset
    actual_matrix = matrix.clone().requires_grad_()
    reference_matrix = matrix.clone().requires_grad_()
    actual = loss(
        embeddings,
        labels,
        pairs if supplied_pairs else None,
        ref_emb=reference_embeddings,
        ref_labels=references if separate_reference else None,
        mat=actual_matrix,
    )
    expected = matrix_reference(
        reference_matrix, labels, references, pairs, 0.7, inverted
    )
    assert actual.dtype == torch.float64
    torch.testing.assert_close(actual, expected, rtol=3e-7, atol=1e-9)
    actual.backward()
    expected.backward()
    torch.testing.assert_close(
        actual_matrix.grad, reference_matrix.grad, rtol=3e-7, atol=1e-9
    )
    torch.testing.assert_close(actual_matrix.detach(), matrix)


def supcon_labels(values, loss_class):
    labels = torch.tensor(values, dtype=torch.long, device=TEST_DEVICE)
    if loss_class is losses.MultiSupConLoss:
        return F.one_hot(labels, num_classes=2).bool()
    return labels


@pytest.mark.parametrize("loss_class", [losses.SupConLoss, losses.MultiSupConLoss])
@pytest.mark.parametrize(
    "dtype,offset,temperature",
    [
        (torch.float32, 0, 1),
        (torch.float32, 1e8, 1),
        (torch.float64, 1e16, 1),
        (torch.float32, 1e38, 0.1),
        (torch.float16, 0.7, 1e-5),
        (torch.bfloat16, 0.7, 1e-5),
    ],
)
def test_supcon_equal_scores_preserve_loss_and_matrix_gradients(
    loss_class, dtype, offset, temperature
):
    labels = supcon_labels([0, 0, 1, 1], loss_class)
    embeddings = torch.ones(4, 2, dtype=dtype, device=TEST_DEVICE)
    matrix = torch.full((4, 4), offset, dtype=dtype, device=TEST_DEVICE)
    actual_matrix = matrix.clone().requires_grad_()
    loss = loss_class(temperature=temperature)(embeddings, labels, mat=actual_matrix)
    expected_dtype = (
        torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
    )
    assert loss.dtype == expected_dtype
    torch.testing.assert_close(loss, loss.new_tensor(math.log(3)))
    loss.backward()
    gradient = torch.full_like(matrix, 1 / (12 * temperature))
    gradient.fill_diagonal_(0)
    gradient[[0, 1, 2, 3], [1, 0, 3, 2]] = -1 / (6 * temperature)
    torch.testing.assert_close(actual_matrix.grad, gradient)
    torch.testing.assert_close(actual_matrix.detach(), matrix)


@pytest.mark.parametrize("loss_class", [losses.SupConLoss, losses.MultiSupConLoss])
@pytest.mark.parametrize(
    "dtype,scale,temperature",
    [(torch.float32, 1e4, 1), (torch.float64, 1e8, 1), (torch.float32, 1e19, 0.1)],
)
def test_supcon_equal_reference_scores_keep_embedding_gradients(
    loss_class, dtype, scale, temperature
):
    query = torch.tensor(
        [[scale, 0]], dtype=dtype, device=TEST_DEVICE, requires_grad=True
    )
    references = query.detach().repeat(3, 1).requires_grad_()
    loss_func = loss_class(
        temperature=temperature,
        distance=distances.DotProductSimilarity(normalize_embeddings=False),
    )
    loss = loss_func(
        query,
        supcon_labels([0], loss_class),
        ref_emb=references,
        ref_labels=supcon_labels([0, 1, 1], loss_class),
    )
    torch.testing.assert_close(loss, query.new_tensor(math.log(3)))
    loss.backward()
    gradient = references.new_tensor([[-2 / 3, 0], [1 / 3, 0], [1 / 3, 0]])
    torch.testing.assert_close(references.grad / scale * temperature, gradient)
    torch.testing.assert_close(
        query.grad / scale * temperature, torch.zeros_like(query), rtol=0, atol=3e-7
    )


@pytest.mark.parametrize("loss_class", [losses.SupConLoss, losses.MultiSupConLoss])
def test_supcon_half_cosine_references_at_small_temperature(loss_class):
    temperature = 1.05e-5
    query = torch.tensor(
        [[1.0, 0]], dtype=torch.float16, device=TEST_DEVICE, requires_grad=True
    )
    references = torch.ones_like(query).repeat(3, 1).requires_grad_()
    expected_query = query.detach().double().requires_grad_()
    expected_references = references.detach().double().requires_grad_()
    logits = (
        F.normalize(expected_query, dim=1) @ F.normalize(expected_references, dim=1).T
    ) / temperature
    expected = -F.log_softmax(logits, dim=1)[0, 0]
    actual = loss_class(temperature=temperature)(
        query,
        supcon_labels([0], loss_class),
        ref_emb=references,
        ref_labels=supcon_labels([0, 1, 1], loss_class),
    )
    torch.testing.assert_close(actual.double(), expected, rtol=1e-6, atol=1e-7)
    actual.backward()
    expected.backward()
    assert expected_query.grad is not None
    assert expected_references.grad is not None
    torch.testing.assert_close(query.grad, expected_query.grad.to(query.dtype))
    torch.testing.assert_close(
        references.grad, expected_references.grad.to(query.dtype)
    )


@pytest.mark.parametrize("loss_class", [losses.SupConLoss, losses.MultiSupConLoss])
@pytest.mark.parametrize("temperature", [0.7, -0.7])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_supcon_mined_references_exclude_large_scores_and_unused_rows(
    loss_class, temperature, dtype
):
    query = torch.tensor(
        [[1.0, 0], [2, 0]], dtype=dtype, device=TEST_DEVICE, requires_grad=True
    )
    references = torch.tensor(
        [[0.0, 0], [1, 0], [-1, 0], [1e20, 0]],
        dtype=dtype,
        device=TEST_DEVICE,
        requires_grad=True,
    )
    expected_query = query.detach().double().requires_grad_()
    expected_references = references.detach().double().requires_grad_()
    logits = expected_query[:1] @ expected_references[:3].T / temperature
    expected = -F.log_softmax(logits, dim=1)[0, 0]
    pairs = PairIndices(
        *(torch.tensor(x, device=TEST_DEVICE) for x in ([0], [0], [0, 0], [1, 2]))
    )
    actual = loss_class(
        temperature=temperature,
        distance=distances.DotProductSimilarity(normalize_embeddings=False),
    )(
        query,
        supcon_labels([0, 1], loss_class),
        pairs,
        ref_emb=references,
        ref_labels=supcon_labels([0, 1, 1, 1], loss_class),
    )
    torch.testing.assert_close(actual, expected.to(dtype))
    actual.backward()
    expected.backward()
    assert expected_query.grad is not None
    assert expected_references.grad is not None
    torch.testing.assert_close(query.grad, expected_query.grad.to(dtype))
    torch.testing.assert_close(references.grad, expected_references.grad.to(dtype))


@pytest.mark.parametrize("loss_class", [losses.SupConLoss, losses.MultiSupConLoss])
@pytest.mark.parametrize("empty_references", [False, True])
def test_supcon_missing_positive_references_return_differentiable_zero(
    loss_class, empty_references
):
    query = torch.ones(2, 2, device=TEST_DEVICE, requires_grad=True)
    references = torch.ones(0 if empty_references else 3, 2, device=TEST_DEVICE)
    actual = loss_class()(
        query,
        supcon_labels([0, 0], loss_class),
        ref_emb=references,
        ref_labels=supcon_labels([] if empty_references else [1, 1, 1], loss_class),
    )
    torch.testing.assert_close(actual, query.new_zeros(()))
    actual.backward()
    torch.testing.assert_close(query.grad, torch.zeros_like(query))


def test_multisupcon_zero_weight_positives_ignore_unbounded_log_probabilities():
    query = torch.ones(1, 2, device=TEST_DEVICE)
    references = torch.ones(2, 2, device=TEST_DEVICE)
    matrix = torch.tensor([[-1e38, 1e38]], device=TEST_DEVICE, requires_grad=True)
    actual = losses.MultiSupConLoss(temperature=0.1, threshold=0)(
        query,
        supcon_labels([0], losses.MultiSupConLoss),
        ref_emb=references,
        ref_labels=supcon_labels([1, 1], losses.MultiSupConLoss),
        mat=matrix,
    )
    torch.testing.assert_close(actual, matrix.new_zeros(()))
    actual.backward()
    torch.testing.assert_close(matrix.grad, torch.zeros_like(matrix))


@pytest.mark.parametrize("loss_class", [losses.SupConLoss, losses.MultiSupConLoss])
@pytest.mark.parametrize("temperature", [4, -4])
def test_supcon_opposite_finite_scores_preserve_representable_loss_and_gradients(
    loss_class, temperature
):
    query = torch.ones(1, 2, device=TEST_DEVICE)
    references = torch.ones(3, 2, device=TEST_DEVICE)
    matrix = torch.tensor([[-3e38, 3e38, 3e38]], device=TEST_DEVICE)
    matrix = (matrix if temperature > 0 else -matrix).requires_grad_()
    reference_matrix = matrix.detach().double().requires_grad_()
    expected = -F.log_softmax(reference_matrix / temperature, dim=1)[0, 0]
    actual = loss_class(temperature=temperature)(
        query,
        supcon_labels([0], loss_class),
        ref_emb=references,
        ref_labels=supcon_labels([0, 1, 1], loss_class),
        mat=matrix,
    )
    torch.testing.assert_close(actual, expected.to(matrix.dtype))
    actual.backward()
    expected.backward()
    assert reference_matrix.grad is not None
    torch.testing.assert_close(matrix.grad, reference_matrix.grad.to(matrix.dtype))


@pytest.mark.parametrize("loss_class", [losses.SupConLoss, losses.MultiSupConLoss])
def test_supcon_keeps_large_half_terms_before_mean_reduction(loss_class):
    query = torch.ones(2, 2, dtype=torch.float16, device=TEST_DEVICE)
    labels = supcon_labels([0, 1], loss_class)
    matrix = torch.tensor(
        [[0.0, 1.0], [0.0, 0.0]],
        dtype=torch.float16,
        device=TEST_DEVICE,
        requires_grad=True,
    )
    reference = matrix.detach().double().requires_grad_()
    expected = -F.log_softmax(reference / 1e-5, dim=1).diagonal().mean()
    actual = loss_class(temperature=1e-5, reducer=reducers.MeanReducer())(
        query, labels, ref_emb=query.clone(), ref_labels=labels, mat=matrix
    )
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual.double(), expected, rtol=1e-6, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual, matrix)[0],
        torch.autograd.grad(expected, reference)[0].half(),
    )
