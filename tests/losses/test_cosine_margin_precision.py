import math

import pytest
import torch
import torch.nn.functional as F

from pytorch_metric_learning import losses

from .. import TEST_DEVICE

KINDS = (
    "CosFaceLoss",
    "ArcFaceLoss",
    "SubCenterArcFaceLoss",
    "DynamicArcFaceLoss",
    "LargeMarginSoftmaxLoss",
    "SphereFaceLoss",
)
DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def make_model(kind, dtype, *, scale=64, zero_margin=False):
    if kind == "DynamicArcFaceLoss":
        model = losses.DynamicArcFaceLoss(
            [1, 4], 2, margin_bounds=(0, 0.5), scale=scale
        )
    else:
        options = {"scale": scale}
        if kind in ("LargeMarginSoftmaxLoss", "SphereFaceLoss"):
            options["margin"] = 1
        elif zero_margin:
            options["margin"] = 0
        model = getattr(losses, kind)(2, 2, **options)
    return model.to(TEST_DEVICE, dtype)


def set_centers(model, first, second):
    subcenters = getattr(model, "sub_centers", 1)
    centers = []
    for center in (first, second):
        centers.extend([center, *[[-1.0, 0.0], [0.0, -1.0]][: subcenters - 1]])
    with torch.no_grad():
        model.weight.copy_(model.weight.new_tensor(centers))


def independent_logits(kind, model, query, weights):
    subcenters = getattr(model, "sub_centers", 1)
    selected = weights[::subcenters]
    cosine = F.normalize(query, dim=1) @ F.normalize(selected, dim=1).T
    target = cosine[:, 0]
    if kind == "CosFaceLoss":
        target = target - model.margin
    elif kind in ("ArcFaceLoss", "SubCenterArcFaceLoss", "DynamicArcFaceLoss"):
        margin = (
            float(model.class_margins[0])
            if kind == "DynamicArcFaceLoss"
            else model.margin
        )
        if margin:
            target = torch.cos(torch.acos(target) + margin)
    logits = torch.stack((target, cosine[:, 1]), dim=1)
    if kind in ("LargeMarginSoftmaxLoss", "SphereFaceLoss"):
        logits = logits * query.norm(dim=1, keepdim=True)
    if kind == "LargeMarginSoftmaxLoss":
        logits = logits * selected.norm(dim=1)
    return logits * model.scale


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_small_losses_preserve_target_center_and_embedding_gradients(kind, dtype):
    model = make_model(kind, dtype)
    negative = 0.75 if kind in KINDS[-2:] else 0.3984375
    set_centers(
        model,
        [0.875, math.sqrt(1 - 0.875**2)],
        [negative, math.sqrt(1 - negative**2)],
    )
    query = torch.tensor(
        [[1.0, 0.0]], device=TEST_DEVICE, dtype=dtype, requires_grad=True
    )
    exact_query = query.detach().double().requires_grad_()
    exact_weights = model.weight.detach().double().requires_grad_()
    logits = independent_logits(kind, model, exact_query, exact_weights)
    expected = F.softplus(logits[:, 1] - logits[:, 0]).mean()
    expected_gradients = torch.autograd.grad(expected, (exact_query, exact_weights))
    actual = model(query, torch.tensor([0], device=TEST_DEVICE))
    actual_gradients = torch.autograd.grad(actual, (query, model.weight))
    expected_dtype = torch.float32 if dtype in DTYPES[:2] else dtype
    assert actual.dtype == expected_dtype
    assert actual > 0
    assert actual_gradients[1][0].abs().max() > 0
    tolerance = {
        torch.float16: 0.04,
        torch.bfloat16: 0.15,
        torch.float32: 0.005,
        torch.float64: 1e-10,
    }[dtype]
    torch.testing.assert_close(actual.double(), expected, rtol=tolerance, atol=1e-10)
    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        assert torch.isfinite(actual_gradient).all()
        absolute_tolerance = max(
            2e-7,
            float(expected_gradient.abs().max()) * torch.finfo(dtype).eps * 2,
        )
        torch.testing.assert_close(
            actual_gradient.double(),
            expected_gradient,
            rtol=tolerance,
            atol=absolute_tolerance,
        )


@pytest.mark.parametrize("kind", [k for k in KINDS if k != "DynamicArcFaceLoss"])
@pytest.mark.parametrize("dtype", DTYPES)
def test_equal_classes_keep_finite_loss_and_gradients_before_scaling(kind, dtype):
    model = make_model(kind, dtype, scale=1e5, zero_margin=True)
    set_centers(model, [1.0, 0.0], [0.0, 1.0])
    query = torch.tensor(
        [[1.0, 1.0], [1.0, 1.0]],
        device=TEST_DEVICE,
        dtype=dtype,
        requires_grad=True,
    )
    exact_query = query.detach().double().requires_grad_()
    exact_weights = model.weight.detach().double().requires_grad_()
    logits = independent_logits(kind, model, exact_query, exact_weights)
    expected = F.softplus(logits[:, 1] - logits[:, 0]).mean()
    expected_gradients = torch.autograd.grad(expected, (exact_query, exact_weights))
    actual = model(query, torch.tensor([0, 0], device=TEST_DEVICE))
    gradients = torch.autograd.grad(actual, (query, model.weight))
    torch.testing.assert_close(actual.double(), expected, rtol=1e-6, atol=1e-7)
    tolerance = 0.01 if dtype in DTYPES[:2] else 1e-6
    for gradient, expected_gradient in zip(gradients, expected_gradients, strict=True):
        assert torch.isfinite(gradient).all()
        torch.testing.assert_close(
            gradient.double(), expected_gradient, rtol=tolerance, atol=0.02
        )
