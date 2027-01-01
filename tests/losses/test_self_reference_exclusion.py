import pytest
import torch

from pytorch_metric_learning import losses
from pytorch_metric_learning.miners import PairMarginMiner

from .. import TEST_DEVICE


def nca_without_own_rows(query, labels, memory, memory_labels, own_rows, scale):
    values = []
    for anchor, label, own in zip(query, labels, own_rows, strict=True):
        keep = torch.arange(len(memory), device=memory.device) != own
        references = torch.nn.functional.normalize(memory[keep], dim=1)
        anchor = torch.nn.functional.normalize(anchor, dim=0)
        scores = -scale * (anchor - references).square().sum(dim=1)
        positive = memory_labels[keep] == label
        if positive.any():
            values.append(scores.logsumexp(0) - scores[positive].logsumexp(0))
    return torch.stack(values).mean()


def wrap(loss, nested):
    return losses.MultipleLosses({"nca": loss}) if nested else loss


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("scale", [1, 20])
def test_memory_skips_each_anchors_queued_copy(scale, nested):
    torch.manual_seed(0)
    loss_func = losses.CrossBatchMemory(
        wrap(losses.NCALoss(softmax_scale=scale), nested),
        embedding_size=8,
        memory_size=20,
    ).to(TEST_DEVICE, torch.float64)
    for step in range(5):
        embeddings = torch.randn(
            6, 8, device=TEST_DEVICE, dtype=torch.float64, requires_grad=True
        )
        labels = torch.randint(0, 3, (6,), device=TEST_DEVICE)
        own_rows = torch.arange(step * 6, step * 6 + 6, device=TEST_DEVICE) % 20
        loss = loss_func(embeddings, labels)
        filled = 20 if loss_func.has_been_filled else loss_func.queue_idx
        expected = nca_without_own_rows(
            embeddings,
            labels,
            loss_func.embedding_memory[:filled],
            loss_func.label_memory[:filled],
            own_rows,
            scale,
        )
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(
            torch.autograd.grad(loss, embeddings),
            torch.autograd.grad(expected, embeddings),
        )


def test_queued_copy_is_not_a_positive_for_a_lone_query():
    loss_func = losses.CrossBatchMemory(losses.NCALoss(), 4, 16).to(TEST_DEVICE)
    embeddings = torch.randn(3, 4, device=TEST_DEVICE, requires_grad=True)
    loss = loss_func(embeddings, torch.arange(3, device=TEST_DEVICE))
    (gradient,) = torch.autograd.grad(loss, embeddings)
    assert loss.item() == 0
    assert not gradient.any()


def test_memory_miner_still_weights_anchors():
    embeddings = torch.randn(6, 8, device=TEST_DEVICE, dtype=torch.float64)
    labels = torch.tensor([0, 0, 1, 1, 2, 2], device=TEST_DEVICE)
    miner = PairMarginMiner(pos_margin=0.9, neg_margin=1.3)
    memory = losses.CrossBatchMemory(losses.NCALoss(), 8, 12, miner=miner)
    actual = memory.to(TEST_DEVICE, torch.float64)(embeddings, labels)
    pairs = miner(embeddings, labels)
    counts = torch.bincount(torch.cat([pairs[0], pairs[2]]), minlength=6)
    per_query = losses.NCALoss().loss_terms(embeddings, labels)["loss"]["losses"]
    torch.testing.assert_close(actual, (per_query * counts / counts.max()).mean())


def test_unqueued_anchors_compare_with_every_reference():
    embeddings = torch.randn(6, 8, device=TEST_DEVICE, dtype=torch.float64)
    labels = torch.tensor([0, 1, 0, 1, 0, 1], device=TEST_DEVICE)
    queued = torch.tensor([0, 0, 1, 1, 1, 1], dtype=torch.bool, device=TEST_DEVICE)
    memory = losses.CrossBatchMemory(losses.NCALoss(), 8, 12)
    actual = memory.to(TEST_DEVICE, torch.float64)(
        embeddings, labels, enqueue_mask=queued
    )
    expected = nca_without_own_rows(
        embeddings[~queued],
        labels[~queued],
        embeddings[queued],
        labels[queued],
        [-1] * 2,
        1,
    )
    torch.testing.assert_close(actual, expected)


def test_distinct_duplicate_of_the_query_stays_a_positive():
    query = torch.tensor([[1.0, 0.0]], device=TEST_DEVICE)
    memory = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], device=TEST_DEVICE)
    loss = losses.NCALoss()(
        query,
        torch.tensor([0], device=TEST_DEVICE),
        ref_emb=memory,
        ref_labels=torch.tensor([0, 0, 1], device=TEST_DEVICE),
        self_idx=torch.tensor([1], device=TEST_DEVICE),
    )
    expected = torch.log1p(torch.exp(torch.tensor(-2.0, device=TEST_DEVICE)))
    torch.testing.assert_close(loss, expected)


@pytest.mark.parametrize(
    ("loss", "self_idx", "with_reference", "error", "message"),
    [
        (losses.ContrastiveLoss(), [0, 1], True, ValueError, "does not use self_idx"),
        (losses.NCALoss(), [0, 1], False, ValueError, "requires ref_emb"),
        (losses.NCALoss(), [0], True, ValueError, "one reference row per embedding"),
        (losses.NCALoss(), [0.0, 1.0], True, TypeError, "int64 or int32"),
    ],
)
def test_invalid_self_idx(loss, self_idx, with_reference, error, message):
    embeddings = torch.randn(2, 4, device=TEST_DEVICE)
    labels = torch.tensor([0, 0], device=TEST_DEVICE)
    reference = {"ref_emb": embeddings, "ref_labels": labels} if with_reference else {}
    with pytest.raises(error, match=message):
        loss(
            embeddings,
            labels,
            self_idx=torch.tensor(self_idx, device=TEST_DEVICE),
            **reference,
        )
