import numpy as np
import pytest
import torch

from pytorch_metric_learning.evaluation import AccuracyCalculator


@pytest.mark.parametrize("numpy_inputs", [False, True])
@pytest.mark.parametrize("integer_dtype", [torch.int16, torch.int32, torch.int64])
@pytest.mark.parametrize("integer_query", [False, True])
def test_mixed_integer_double_inputs_preserve_nearest_neighbor(
    numpy_inputs, integer_dtype, integer_query
):
    if integer_query:
        query = torch.tensor([[10]], dtype=integer_dtype)
        reference = torch.tensor([[10.5000000001], [9.5]], dtype=torch.float64)
    else:
        query = torch.tensor([[10.5000000001]], dtype=torch.float64)
        reference = torch.tensor([[10], [11]], dtype=integer_dtype)
    query_before, reference_before = query.clone(), reference.clone()
    expected_distances = [
        (float(query[0, 0]) - float(row[0])) ** 2 for row in reference
    ]
    assert expected_distances[1] < expected_distances[0]
    if numpy_inputs:
        query, reference = query.numpy(), reference.numpy()
    calculator = AccuracyCalculator(include=("precision_at_1", "mean_reciprocal_rank"))
    labels, reference_labels = torch.tensor([1]), torch.tensor([0, 1])
    assert calculator.get_accuracy(query, labels, reference, reference_labels) == {
        "precision_at_1": 1.0,
        "mean_reciprocal_rank": 1.0,
    }
    assert calculator.get_accuracy_per_class(
        query, labels, reference, reference_labels
    ) == {"precision_at_1": {1: 1.0}, "mean_reciprocal_rank": {1: 1.0}}
    torch.testing.assert_close(torch.as_tensor(query), query_before)
    torch.testing.assert_close(torch.as_tensor(reference), reference_before)


@pytest.mark.parametrize("integer_inputs", [torch.tensor, np.array])
def test_integer_coordinates_convert_directly_to_double(integer_inputs):
    reference = integer_inputs([[2**24], [2**24 + 1]])
    query = torch.tensor([[2**24 + 1]], dtype=torch.float64)
    calculator = AccuracyCalculator(include=("precision_at_1",))
    assert calculator.get_accuracy(
        query, torch.tensor([1]), reference, torch.tensor([0, 1])
    ) == {"precision_at_1": 1.0}


def test_double_query_range_is_not_limited_by_integer_reference():
    calculator = AccuracyCalculator(include=("precision_at_1",))
    assert calculator.get_accuracy(
        torch.tensor([[1e40]], dtype=torch.float64),
        torch.tensor([0]),
        torch.tensor([[0]]),
        torch.tensor([0]),
    ) == {"precision_at_1": 1.0}


@pytest.mark.parametrize(
    ("query_dtype", "reference_dtype", "expected_dtype"),
    [
        (torch.int64, torch.int32, torch.float32),
        (torch.float16, torch.int64, torch.float32),
        (torch.int64, torch.bfloat16, torch.float32),
        (torch.float64, torch.int64, torch.float64),
        (torch.int64, torch.float64, torch.float64),
        (torch.float16, torch.float16, torch.float16),
        (torch.float32, torch.float32, torch.float32),
        (torch.float64, torch.float32, torch.float64),
    ],
)
def test_backend_receives_promoted_dtype(query_dtype, reference_dtype, expected_dtype):
    calculator = AccuracyCalculator(include=("precision_at_1",))
    backend = calculator.knn_func
    observed = []

    def search(query, k, reference, ref_includes_query):
        observed.append((query.dtype, reference.dtype))
        return backend(query, k, reference, ref_includes_query)

    calculator.knn_func = search
    query = torch.tensor([[0.0]], dtype=query_dtype)
    reference = torch.tensor([[0.0], [2.0]], dtype=reference_dtype)
    assert calculator.get_accuracy(
        query, torch.tensor([0]), reference, torch.tensor([0, 1])
    ) == {"precision_at_1": 1.0}
    assert observed == [(expected_dtype, expected_dtype)]
