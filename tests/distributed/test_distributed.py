import unittest
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from pytorch_metric_learning.distances import LpDistance
from pytorch_metric_learning.distributed import (
    DistributedLossWrapper,
    DistributedMinerWrapper,
)
from pytorch_metric_learning.losses import (
    ContrastiveLoss,
    CrossBatchMemory,
    MarginLoss,
    MultipleLosses,
    NCALoss,
    NormalizedSoftmaxLoss,
)
from pytorch_metric_learning.miners import BatchEasyHardMiner, PairMarginMiner
from pytorch_metric_learning.types import DistributedObjective, PairIndices

from .. import TEST_DEVICE, TEST_DTYPES, helpers


def assert_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    if torch.float16 in (actual.dtype, expected.dtype):
        torch.testing.assert_close(
            actual.double(), expected.double(), atol=2e-3, rtol=2e-3
        )
    else:
        torch.testing.assert_close(actual, expected)


def contrastive_reference(
    query: torch.Tensor,
    query_labels: torch.Tensor,
    reference: torch.Tensor,
    reference_labels: torch.Tensor,
    self_indices: torch.Tensor | None = None,
    pairs: tuple[torch.Tensor, ...] | None = None,
    pos_margin: float = 0.1,
) -> torch.Tensor:
    distances = torch.linalg.vector_norm(query[:, None] - reference[None, :], dim=-1)
    positive = query_labels[:, None] == reference_labels[None, :]
    negative = ~positive
    if self_indices is not None:
        positive[torch.arange(len(query), device=query.device), self_indices] = False
    if pairs is not None:
        positive = torch.zeros_like(positive)
        negative = torch.zeros_like(negative)
        positive[pairs[0], pairs[1]] = True
        negative[pairs[2], pairs[3]] = True
    positives = F.relu(distances[positive] - pos_margin)
    negatives = F.relu(1.2 - distances[negative])
    return positives.sum() / positives.count_nonzero().clamp_min(
        1
    ) + negatives.sum() / negatives.count_nonzero().clamp_min(1)


def observed_gradient(tensor: torch.Tensor) -> torch.Tensor:
    gradient = tensor.grad
    assert gradient is not None
    return gradient


def make_pair_loss(pos_margin: float = 0.1) -> ContrastiveLoss:
    return ContrastiveLoss(
        pos_margin=pos_margin,
        neg_margin=1.2,
        distance=LpDistance(normalize_embeddings=False),
    )


def make_inputs(
    device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    embeddings = torch.tensor(
        [[0.1, 0.2], [0.3, 0.4], [0.8, 0.5], [0.7, 0.1], [0.4, -0.2]],
        device=device,
        dtype=dtype,
    )
    return embeddings, torch.tensor([0, 0, 1, 1, 0], device=device)


def rank_slice(sizes: tuple[int, int], rank: int) -> slice:
    start = sum(sizes[:rank])
    return slice(start, start + sizes[rank])


def check_global_pairs(rank: int, device: torch.device, dtype: torch.dtype) -> None:
    inputs, labels = make_inputs(device, dtype)
    for sizes in ((2, 3), (0, 5), (5, 0), (0, 0)):
        selected = rank_slice(sizes, rank)
        query = inputs[: sum(sizes)].clone().requires_grad_()
        query_labels = labels[: sum(sizes)]
        self_indices = torch.arange(len(query), device=device)
        expected = contrastive_reference(
            query, query_labels, query, query_labels, self_indices
        )
        expected_gradient = torch.autograd.grad(expected, query)[0]
        local = query.detach()[selected].clone().requires_grad_()
        actual = DistributedLossWrapper(make_pair_loss())(local, query_labels[selected])
        actual.backward()
        assert_close(actual, expected)
        assert_close(observed_gradient(local) / 2, expected_gradient[selected])


def check_reference_pairs(rank: int, device: torch.device, dtype: torch.dtype) -> None:
    inputs, labels = make_inputs(device, dtype)
    query = inputs.clone().requires_grad_()
    reference = (inputs[:4] + 0.15).requires_grad_()
    reference_labels = torch.tensor([0, 1, 0, 1], device=device)
    query_slice, reference_slice = rank_slice((2, 3), rank), rank_slice((3, 1), rank)
    local = query.detach()[query_slice].clone().requires_grad_()
    local_reference = reference.detach()[reference_slice].clone().requires_grad_()
    miner = DistributedMinerWrapper(
        PairMarginMiner(
            pos_margin=0.2,
            neg_margin=0.9,
            distance=LpDistance(normalize_embeddings=False),
        )
    )
    pairs = miner(
        local,
        labels[query_slice],
        ref_emb=local_reference,
        ref_labels=reference_labels[reference_slice],
    )
    distances = torch.linalg.vector_norm(query[:, None] - reference[None, :], dim=-1)
    matches = labels[:, None] == reference_labels[None, :]
    expected_pairs = (
        *torch.where(matches & (distances > 0.2)),
        *torch.where(~matches & (distances < 0.9)),
    )
    for actual_indices, expected_indices in zip(pairs, expected_pairs, strict=True):
        assert_close(actual_indices, expected_indices)
    expected = contrastive_reference(
        query, labels, reference, reference_labels, pairs=expected_pairs
    )
    query_gradient, reference_gradient = torch.autograd.grad(
        expected, (query, reference)
    )
    actual = DistributedLossWrapper(make_pair_loss())(
        local, indices_tuple=pairs, ref_emb=local_reference
    )
    actual.backward()
    assert_close(actual, expected)
    assert_close(observed_gradient(local) / 2, query_gradient[query_slice])
    assert_close(
        observed_gradient(local_reference) / 2, reference_gradient[reference_slice]
    )


class ProxyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = torch.nn.Linear(2, 2, bias=False)
        self.proxy_loss = NormalizedSoftmaxLoss(
            num_classes=2, embedding_size=2, temperature=0.5
        )
        self.objective = DistributedLossWrapper(self.proxy_loss)

    def forward(self, inputs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return self.objective(self.encoder(inputs), labels)


def check_trainable_loss(rank: int, device: torch.device, dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    model = ProxyModel().to(device=device, dtype=dtype)
    ddp = DistributedDataParallel(
        model, device_ids=[rank] if device.type == "cuda" else None
    )
    inputs, labels = make_inputs(device, dtype)
    encoder = model.encoder.weight.detach().clone().requires_grad_()
    proxies = model.proxy_loss.weight.detach().clone().requires_grad_()
    embedded = F.normalize(F.linear(inputs, encoder), dim=1)
    logits = embedded @ F.normalize(proxies, dim=1).t() / 0.5
    expected = -F.log_softmax(logits, dim=1)[
        torch.arange(len(labels), device=device), labels
    ].mean()
    encoder_gradient, proxy_gradient = torch.autograd.grad(expected, (encoder, proxies))
    selected = rank_slice((2, 3), rank)
    actual = ddp(inputs[selected], labels[selected])
    actual.backward()
    assert_close(actual, expected)
    assert_close(observed_gradient(model.encoder.weight), encoder_gradient)
    assert_close(observed_gradient(model.proxy_loss.weight), proxy_gradient)


def check_memory(rank: int, device: torch.device, dtype: torch.dtype) -> None:
    inputs, labels = make_inputs(device, dtype)
    selected = rank_slice((2, 3), rank)
    for mask in (None, torch.tensor([True, False, True, False, False], device=device)):
        reference = CrossBatchMemory(
            make_pair_loss(), embedding_size=2, memory_size=7
        ).to(TEST_DEVICE, dtype)
        memory = CrossBatchMemory(make_pair_loss(), embedding_size=2, memory_size=7)
        memory = memory.to(TEST_DEVICE, dtype)
        wrapped = DistributedLossWrapper(memory)
        for step in range(4):
            query = (inputs + step * 0.2).requires_grad_()
            expected = reference(query, labels, enqueue_mask=mask)
            expected_gradient = torch.autograd.grad(expected, query)[0]
            local = query.detach()[selected].clone().requires_grad_()
            local_mask = mask[selected] if mask is not None else None
            actual = wrapped(local, labels[selected], enqueue_mask=local_mask)
            actual.backward()
            assert_close(actual, expected)
            assert_close(observed_gradient(local) / 2, expected_gradient[selected])
            assert_close(memory.embedding_memory, reference.embedding_memory)
            assert_close(memory.label_memory, reference.label_memory)
            assert memory.queue_idx == reference.queue_idx
            assert memory.has_been_filled == reference.has_been_filled


def gathered_rows(tensor: torch.Tensor, size: int) -> list[torch.Tensor]:
    rows = [torch.empty((size, *tensor.shape[1:])).to(tensor) for _ in range(2)]
    dist.all_gather(rows, tensor)
    return rows


class ExpectedQueue:
    def __init__(self, capacity: int, like: torch.Tensor) -> None:
        self.embeddings = like.new_zeros(capacity, like.shape[1])
        self.labels = torch.zeros(capacity, dtype=torch.long, device=like.device)
        self.position = 0
        self.filled = False

    def enqueue(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        capacity = len(self.labels)
        slots = [(self.position + i) % capacity for i in range(len(labels))]
        positions = torch.tensor(slots, dtype=torch.long, device=labels.device)
        self.embeddings[positions] = embeddings
        self.labels[positions] = labels
        self.filled = self.filled or self.position + len(labels) >= capacity
        self.position = (self.position + len(labels)) % capacity
        return positions

    def visible(self) -> tuple[torch.Tensor, torch.Tensor]:
        end = len(self.labels) if self.filled else self.position
        return self.embeddings[:end], self.labels[:end]


SELF_PAIR_MARGIN = -1.0


def check_local_memory(
    rank: int, device: torch.device, dtype: torch.dtype, sizes: tuple[int, int]
) -> None:
    inputs, labels = make_inputs(device, dtype)
    total = sum(sizes)
    inputs, labels = inputs[:total], labels[:total]
    selected = rank_slice(sizes, rank)
    mask_values = [True, True, False, False, True][:total]
    masks = (None, torch.tensor(mask_values, dtype=torch.bool, device=device))
    for mask in masks:
        memory = CrossBatchMemory(
            make_pair_loss(SELF_PAIR_MARGIN), embedding_size=2, memory_size=7
        )
        memory = memory.to(TEST_DEVICE, dtype)
        wrapped = DistributedLossWrapper(memory, objective="local_anchor")
        expected_queue = ExpectedQueue(7, inputs)
        for step in range(4):
            batch = inputs + step * 0.2
            queued = batch if mask is None else batch[mask]
            queued_labels = labels if mask is None else labels[mask]
            positions = expected_queue.enqueue(queued, queued_labels)
            if mask is None:
                local_rows = torch.arange(total, device=device)[selected]
                anchor_slots = positions[selected]
            else:
                local_rows = torch.arange(total, device=device)[selected]
                local_rows = local_rows[~mask[selected]]
                anchor_slots = None
            anchors = batch[local_rows].clone().requires_grad_()
            reference_emb, reference_labels = expected_queue.visible()
            expected = 2 * contrastive_reference(
                anchors,
                labels[local_rows],
                reference_emb,
                reference_labels,
                anchor_slots,
                pos_margin=SELF_PAIR_MARGIN,
            )
            expected_gradient = (
                torch.autograd.grad(expected, anchors)[0]
                if expected.requires_grad
                else torch.zeros_like(anchors)
            )
            local = batch[selected].clone().requires_grad_()
            actual = wrapped(
                local,
                labels[selected],
                enqueue_mask=None if mask is None else mask[selected],
            )
            actual.backward()
            assert_close(actual, expected)
            gradient = observed_gradient(local)
            kept = torch.ones(len(local), dtype=torch.bool, device=device)
            if mask is not None:
                kept = ~mask[selected]
            assert_close(gradient[kept], expected_gradient)
            assert gradient[~kept].abs().sum() == 0
            assert_close(memory.embedding_memory, expected_queue.embeddings)
            assert torch.equal(memory.label_memory, expected_queue.labels)
            assert memory.queue_idx == expected_queue.position
            assert memory.has_been_filled == expected_queue.filled
            first, second = gathered_rows(memory.embedding_memory, 7)
            assert torch.equal(first, second)
            first_labels, second_labels = gathered_rows(memory.label_memory, 7)
            assert torch.equal(first_labels, second_labels)


def check_local_memory_rejects_overflow(
    rank: int, device: torch.device, dtype: torch.dtype
) -> None:
    inputs, labels = make_inputs(device, dtype)
    selected = rank_slice((2, 3), rank)
    memory = CrossBatchMemory(make_pair_loss(), embedding_size=2, memory_size=4)
    memory = memory.to(TEST_DEVICE, dtype)
    wrapped = DistributedLossWrapper(memory, objective="local_anchor")
    try:
        wrapped(inputs[selected], labels[selected])
    except ValueError as error:
        assert "memory_size" in str(error)
    else:
        raise AssertionError("A gathered batch above memory_size must raise")
    assert memory.queue_idx == 0
    assert memory.embedding_memory.abs().sum() == 0


def check_local_memory_with_miner(
    rank: int, device: torch.device, dtype: torch.dtype, sizes: tuple[int, int]
) -> None:
    inputs, labels = make_inputs(device, dtype)
    selected = rank_slice(sizes, rank)
    distance = LpDistance(normalize_embeddings=False)
    miner = BatchEasyHardMiner(
        pos_strategy="hard", neg_strategy="hard", distance=distance
    )
    memory = CrossBatchMemory(
        make_pair_loss(SELF_PAIR_MARGIN),
        embedding_size=2,
        memory_size=7,
        miner=miner,
    ).to(TEST_DEVICE, dtype)
    local = inputs[selected].clone().requires_grad_()
    actual = DistributedLossWrapper(memory, objective="local_anchor")(
        local, labels[selected]
    )
    self_slots = torch.arange(selected.start, selected.stop, device=device)
    anchors = local.detach().clone().requires_grad_()
    mat = torch.linalg.vector_norm(anchors.detach()[:, None] - inputs[None, :], dim=-1)
    different = labels[selected, None] != labels[None, :]
    same = ~different
    same[torch.arange(len(anchors), device=device), self_slots] = False
    rows = torch.where(same.any(dim=1) & different.any(dim=1))[0]
    positive = torch.where(same, mat, -torch.inf).argmax(dim=1)[rows]
    negative = torch.where(different, mat, torch.inf).argmin(dim=1)[rows]
    expected = 2 * contrastive_reference(
        anchors,
        labels[selected],
        inputs,
        labels,
        pairs=(rows, positive, rows, negative),
        pos_margin=SELF_PAIR_MARGIN,
    )
    assert_close(actual, expected)
    actual.backward()
    assert observed_gradient(local).isfinite().all()


def check_local_memory_ddp_gradient(
    rank: int, device: torch.device, dtype: torch.dtype
) -> None:
    inputs, labels = make_inputs(device, dtype)
    sizes = (2, 3)
    torch.manual_seed(5)
    model = torch.nn.Linear(2, 2, device=device, dtype=dtype)
    reference = torch.nn.Linear(2, 2, device=device, dtype=dtype)
    reference.load_state_dict(model.state_dict())
    expected_total: torch.Tensor | None = None
    gathered = reference(inputs).detach()
    for other in range(2):
        rows = rank_slice(sizes, other)
        anchors = reference(inputs[rows])
        slots = torch.arange(rows.start, rows.stop, device=device)
        local_loss = contrastive_reference(
            anchors,
            labels[rows],
            gathered,
            labels,
            slots,
            pos_margin=SELF_PAIR_MARGIN,
        )
        expected_total = (
            local_loss if expected_total is None else expected_total + local_loss
        )
    assert expected_total is not None
    expected_gradient = torch.autograd.grad(expected_total, reference.weight)[0]
    wrapped = DistributedDataParallel(
        model, device_ids=[device.index] if device.type == "cuda" else None
    )
    memory = CrossBatchMemory(
        make_pair_loss(SELF_PAIR_MARGIN), embedding_size=2, memory_size=7
    )
    loss_func = DistributedLossWrapper(
        memory.to(TEST_DEVICE, dtype), objective="local_anchor"
    )
    selected = rank_slice(sizes, rank)
    loss_func(wrapped(inputs[selected]), labels[selected]).backward()
    assert_close(observed_gradient(model.weight), expected_gradient)


class TrainableMarginModel(torch.nn.Module):
    def __init__(self, memory: bool, objective: DistributedObjective) -> None:
        super().__init__()
        self.encoder = torch.nn.Linear(2, 2)
        self.margin_loss = MarginLoss(margin=0.3, learn_beta=True)
        wrapped = self.margin_loss
        if memory:
            wrapped = CrossBatchMemory(self.margin_loss, 2, memory_size=8)
        self.objective = DistributedLossWrapper(wrapped, objective=objective)

    def forward(self, inputs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return self.objective(self.encoder(inputs), labels)


def margin_reference(
    query: torch.Tensor,
    query_labels: torch.Tensor,
    reference: torch.Tensor,
    reference_labels: torch.Tensor,
    self_indices: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    distances = torch.linalg.vector_norm(
        F.normalize(query, dim=1)[:, None] - F.normalize(reference, dim=1)[None, :],
        dim=-1,
    )
    terms = []
    for anchor in range(len(query)):
        same = reference_labels == query_labels[anchor]
        for positive in torch.where(same)[0].tolist():
            if positive == self_indices[anchor]:
                continue
            for negative in torch.where(~same)[0].tolist():
                terms.append(F.relu(distances[anchor, positive] - beta + 0.3))
                terms.append(F.relu(beta - distances[anchor, negative] + 0.3))
    if not terms:
        return beta.new_zeros(1).sum()
    values = torch.cat([term.reshape(-1) for term in terms])
    return values.sum() / values.count_nonzero().clamp_min(1)


def assert_ranks_agree(tensor: torch.Tensor) -> None:
    flat = tensor.reshape(-1)
    first, second = gathered_rows(flat, len(flat))
    assert torch.equal(first, second)


def check_trainable_loss_on_quiet_rank(
    rank: int,
    device: torch.device,
    dtype: torch.dtype,
    memory: bool,
    sizes: tuple[int, int],
    labels_list: list[int],
) -> None:
    inputs = torch.tensor(
        [[1.0, 0.0], [0.9, 0.1], [1.0, 0.4], [0.8, 0.5], [0.2, 1.0]],
        device=device,
        dtype=dtype,
    )[: sum(sizes)]
    labels = torch.tensor(labels_list, device=device)
    selected = rank_slice(sizes, rank)
    torch.manual_seed(12)
    model = TrainableMarginModel(memory, "local_anchor").to(device=device, dtype=dtype)
    ddp = DistributedDataParallel(
        model,
        device_ids=[rank] if device.type == "cuda" else None,
        find_unused_parameters=True,
    )
    optimizer = torch.optim.SGD(ddp.parameters(), lr=0.01)
    queue = ExpectedQueue(8, inputs)
    betas = [model.margin_loss.beta.item()]
    for step in range(3):
        batch = inputs + step * 0.05
        weight = model.encoder.weight.detach().clone().requires_grad_()
        bias = model.encoder.bias.detach().clone().requires_grad_()
        beta = model.margin_loss.beta.detach().clone().requires_grad_()
        embedded = F.linear(batch, weight, bias)
        slots = torch.arange(len(labels), device=device)
        reference_labels = labels
        if memory:
            slots = queue.enqueue(embedded.detach(), labels)
            _, reference_labels = queue.visible()
        total = beta.new_zeros(())
        for other in range(2):
            rows = rank_slice(sizes, other)
            if rows.start == rows.stop:
                continue
            if memory:
                reference = queue.visible()[0]
            else:
                remote = embedded.detach()
                reference = torch.cat(
                    (remote[: rows.start], embedded[rows], remote[rows.stop :])
                )
            total = total + margin_reference(
                embedded[rows],
                labels[rows],
                reference,
                reference_labels,
                slots[rows],
                beta,
            )
        expected = torch.autograd.grad(
            total, (weight, bias, beta), materialize_grads=True
        )
        optimizer.zero_grad()
        ddp(batch[selected], labels[selected]).backward()
        helpers.assert_close(
            observed_gradient(model.encoder.weight), expected[0], dtype
        )
        helpers.assert_close(observed_gradient(model.encoder.bias), expected[1], dtype)
        helpers.assert_close(
            observed_gradient(model.margin_loss.beta), expected[2], dtype
        )
        assert expected[2].abs().sum() > 0
        assert_ranks_agree(observed_gradient(model.margin_loss.beta))
        optimizer.step()
        assert_ranks_agree(model.margin_loss.beta.detach())
        assert_ranks_agree(model.encoder.weight.detach())
        betas.append(model.margin_loss.beta.item())
    assert len(set(betas)) == len(betas)


def check_trainable_loss_without_tuples(
    rank: int, device: torch.device, dtype: torch.dtype, memory: bool
) -> None:
    inputs, _ = make_inputs(device, dtype)
    objectives: tuple[DistributedObjective, ...] = ("global", "local_anchor")
    for objective in objectives:
        torch.manual_seed(12)
        model = TrainableMarginModel(memory, objective)
        model = model.to(device=device, dtype=dtype)
        ddp = DistributedDataParallel(
            model,
            device_ids=[rank] if device.type == "cuda" else None,
            find_unused_parameters=True,
        )
        optimizer = torch.optim.SGD(ddp.parameters(), lr=0.01)
        labels = torch.tensor([rank * 2, rank * 2 + 1], device=device)
        for step in range(2):
            optimizer.zero_grad()
            loss = ddp(inputs[:2], labels + 4 * step)
            loss.backward()
            optimizer.step()
            assert loss.item() == 0
        assert model.margin_loss.beta.grad is None


def check_local_anchor_case(
    rank: int, device: torch.device, dtype: torch.dtype, sizes: tuple[int, int]
) -> None:
    inputs, labels = make_inputs(device, dtype)
    selected = rank_slice(sizes, rank)
    for use_reference in (False, True):
        query = inputs[selected].clone().requires_grad_()
        references = (
            (inputs + 0.15).requires_grad_() if use_reference else inputs.clone()
        )
        if not use_reference:
            references = torch.cat(
                (references[: selected.start], query, references[selected.stop :])
            )
        self_indices = (
            None
            if use_reference
            else torch.arange(selected.start, selected.stop, device=device)
        )
        expected = (
            contrastive_reference(
                query, labels[selected], references, labels, self_indices
            )
            * 2
        )
        expected_gradient = torch.autograd.grad(expected, query)[0]
        local = query.detach().clone().requires_grad_()
        ref_emb = references.detach()[selected] if use_reference else None
        actual = DistributedLossWrapper(make_pair_loss(), objective="local_anchor")(
            local,
            labels[selected],
            ref_emb=ref_emb,
            ref_labels=labels[selected] if use_reference else None,
        )
        actual.backward()
        assert_close(actual, expected)
        assert_close(observed_gradient(local), expected_gradient)


def check_local_anchor_skips_own_row(
    rank: int, device: torch.device, dtype: torch.dtype, sizes: tuple[int, int]
) -> None:
    inputs, labels = make_inputs(device, dtype)
    selected = rank_slice(sizes, rank)
    distance = LpDistance(normalize_embeddings=False, power=2)
    rows = []
    for index in range(selected.start, selected.stop):
        others = torch.arange(len(inputs), device=device) != index
        scores = -(inputs[index] - inputs[others]).double().square().sum(dim=1)
        positive = labels[others] == labels[index]
        if positive.any():
            rows.append(scores.logsumexp(0) - scores[positive].logsumexp(0))
    expected = torch.stack(rows).mean() * 2 if rows else inputs.new_zeros(())
    for loss in (
        NCALoss(distance=distance),
        MultipleLosses({"nca": NCALoss(distance=distance)}),
    ):
        actual = DistributedLossWrapper(loss, objective="local_anchor")(
            inputs[selected], labels[selected]
        )
        assert_close(actual, expected.to(dtype))


def check_local_miner(
    rank: int, device: torch.device, dtype: torch.dtype, sizes: tuple[int, int]
) -> None:
    inputs, labels = make_inputs(device, dtype)
    selected = rank_slice(sizes, rank)
    miner = DistributedMinerWrapper(
        PairMarginMiner(
            pos_margin=0.2,
            neg_margin=0.9,
            distance=LpDistance(normalize_embeddings=False),
        ),
        objective="local_anchor",
    )
    for use_reference in (False, True):
        references = inputs + 0.15 if use_reference else inputs
        local = inputs[selected]
        actual = miner(
            local,
            labels[selected],
            ref_emb=references[selected] if use_reference else None,
            ref_labels=labels[selected] if use_reference else None,
        )
        distances = torch.linalg.vector_norm(
            local[:, None] - references[None, :], dim=-1
        )
        positive = labels[selected, None] == labels[None, :]
        negative = ~positive
        if not use_reference:
            positive[
                torch.arange(len(local), device=device),
                torch.arange(selected.start, selected.stop, device=device),
            ] = False
        expected = (
            *torch.where(positive & (distances > 0.2)),
            *torch.where(negative & (distances < 0.9)),
        )
        for actual_indices, expected_indices in zip(actual, expected, strict=True):
            assert_close(actual_indices, expected_indices)


def check_local_selecting_miner(
    rank: int, device: torch.device, dtype: torch.dtype, sizes: tuple[int, int]
) -> None:
    inputs, labels = make_inputs(device, dtype)
    selected = rank_slice(sizes, rank)
    miner = DistributedMinerWrapper(
        BatchEasyHardMiner(
            pos_strategy="easy",
            neg_strategy="hard",
            distance=LpDistance(normalize_embeddings=False),
        ),
        objective="local_anchor",
    )
    actual = miner(inputs[selected], labels[selected])
    distances = torch.linalg.vector_norm(
        inputs[selected, None] - inputs[None, :], dim=-1
    )
    local = torch.arange(len(distances), device=device)
    positive = labels[selected, None] == labels[None, :]
    positive[local, local + selected.start] = False
    negative = labels[selected, None] != labels[None, :]
    expected = (
        local,
        distances.masked_fill(~positive, torch.inf).argmin(dim=1),
        local,
        distances.masked_fill(~negative, torch.inf).argmin(dim=1),
    )
    for actual_indices, expected_indices in zip(actual, expected, strict=True):
        assert_close(actual_indices, expected_indices)


def check_local_multiple_losses_miner(
    rank: int, device: torch.device, dtype: torch.dtype, sizes: tuple[int, int]
) -> None:
    inputs, labels = make_inputs(device, dtype)
    selected = rank_slice(sizes, rank)
    miner = BatchEasyHardMiner(
        pos_strategy="easy",
        neg_strategy="hard",
        distance=LpDistance(normalize_embeddings=False),
    )
    wrapper = DistributedLossWrapper(
        MultipleLosses({"pairs": make_pair_loss()}, miners={"pairs": miner}),
        objective="local_anchor",
    )
    actual = wrapper(inputs[selected], labels[selected])
    distances = torch.linalg.vector_norm(
        inputs[selected, None] - inputs[None, :], dim=-1
    )
    local = torch.arange(len(distances), device=device)
    positive = labels[selected, None] == labels[None, :]
    positive[local, local + selected.start] = False
    negative = labels[selected, None] != labels[None, :]
    mined = PairIndices(
        local,
        distances.masked_fill(~positive, torch.inf).argmin(dim=1),
        local,
        distances.masked_fill(~negative, torch.inf).argmin(dim=1),
    )
    expected = make_pair_loss()(
        inputs[selected], labels[selected], mined, inputs, labels
    )
    assert_close(actual, expected * 2)


def assert_raises_on_all_ranks(
    rank: int,
    local_message: str,
    call: Callable[[], object],
    local_error: type[Exception] = ValueError,
) -> None:
    error, message = (
        (local_error, local_message)
        if rank == 1
        else (ValueError, r"ranks \[1\] are invalid")
    )
    with unittest.TestCase().assertRaisesRegex(error, message):
        call()


def check_inconsistent_arguments(rank: int, device: torch.device) -> None:
    inputs, labels = make_inputs(device, torch.float32)
    local = inputs[:2].clone().requires_grad_()
    wrapper = DistributedLossWrapper(make_pair_loss())
    with unittest.TestCase().assertRaisesRegex(
        ValueError, "same wrapper objective and optional arguments"
    ):
        wrapper(local, labels[:2], ref_emb=local.detach() if rank else None)
    malformed_labels = labels[:1] if rank else labels[:2]
    assert_raises_on_all_ranks(
        rank,
        "Number of embeddings must equal number of labels",
        lambda: wrapper(local, malformed_labels),
    )
    misplaced_labels = labels[:2].to("meta") if rank else labels[:2]
    assert_raises_on_all_ranks(
        rank, "labels are on meta", lambda: wrapper(local, misplaced_labels)
    )
    reference_labels = labels[:2].to("meta") if rank else labels[:2]
    assert_raises_on_all_ranks(
        rank,
        "ref_labels are on meta",
        lambda: wrapper(
            local, labels[:2], ref_emb=local.detach(), ref_labels=reference_labels
        ),
    )
    index = torch.arange(2, device=device)
    pairs = (index, index, index, index.float() if rank else index)
    assert_raises_on_all_ranks(
        rank,
        "int64 or int32",
        lambda: wrapper(local, labels[:2], indices_tuple=pairs),
        TypeError,
    )
    miner = DistributedMinerWrapper(PairMarginMiner())
    assert_raises_on_all_ranks(
        rank, "labels are on meta", lambda: miner(local, misplaced_labels)
    )
    with unittest.TestCase().assertRaisesRegex(
        ValueError, "not supported across ranks"
    ):
        miner(local, labels[:2], indices_tuple=(index, index, index, index))
    mask = torch.ones(3 if rank else 2, device=device, dtype=torch.bool)
    memory = DistributedLossWrapper(
        CrossBatchMemory(make_pair_loss(), embedding_size=2).to(TEST_DEVICE)
    )
    assert_raises_on_all_ranks(
        rank,
        "boolean vector",
        lambda: memory(local, labels[:2], enqueue_mask=mask),
    )
    assert memory.loss.queue_idx == 0
    with unittest.TestCase().assertRaisesRegex(ValueError, "boolean vector"):
        memory(local, labels[:2], enqueue_mask=torch.ones(2, device=device))
    with unittest.TestCase().assertRaisesRegex(
        ValueError, "matching dimensions, dtypes"
    ):
        wrapper(local.double() if rank else local, labels[:2])


def run_validation(rank: int, address: str) -> None:
    dist.init_process_group(
        "gloo",
        init_method=address,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=10),
    )
    try:
        check_inconsistent_arguments(rank, torch.device("cpu"))
    finally:
        dist.destroy_process_group()


def run_references(rank: int, address: str, backend: str) -> None:
    device = torch.device(f"cuda:{rank}") if backend == "nccl" else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    dist.init_process_group(
        backend,
        init_method=address,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=45),
    )
    try:
        for dtype in TEST_DTYPES:
            check_global_pairs(rank, device, dtype)
            check_reference_pairs(rank, device, dtype)
            check_trainable_loss(rank, device, dtype)
            check_memory(rank, device, dtype)
            check_local_memory_rejects_overflow(rank, device, dtype)
            check_local_memory_ddp_gradient(rank, device, dtype)
            for memory in (True, False):
                check_trainable_loss_without_tuples(rank, device, dtype, memory)
                for sizes, values in (
                    ((0, 4), [0, 0, 1, 1]),
                    ((4, 0), [0, 0, 1, 1]),
                    ((1, 4), [7, 0, 0, 1, 1]),
                ):
                    check_trainable_loss_on_quiet_rank(
                        rank, device, dtype, memory, sizes, values
                    )
            for sizes in ((2, 3), (0, 5), (5, 0), (0, 0)):
                check_local_memory(rank, device, dtype, sizes)
            for sizes in ((2, 3), (0, 5), (5, 0)):
                check_local_memory_with_miner(rank, device, dtype, sizes)
                check_local_anchor_case(rank, device, dtype, sizes)
                check_local_anchor_skips_own_row(rank, device, dtype, sizes)
                check_local_miner(rank, device, dtype, sizes)
                check_local_selecting_miner(rank, device, dtype, sizes)
                check_local_multiple_losses_miner(rank, device, dtype, sizes)
    finally:
        dist.destroy_process_group()


class TestDistributedReferences(unittest.TestCase):
    def test_two_rank_references(self) -> None:
        backend = "nccl" if TEST_DEVICE.type == "cuda" else "gloo"
        if backend == "nccl":
            self.assertGreaterEqual(
                torch.cuda.device_count(),
                2,
                "Distributed CUDA tests require two visible GPUs",
            )
        with TemporaryDirectory() as directory:
            address = (Path(directory) / "rendezvous").as_uri()
            mp.spawn(run_references, args=(address, backend), nprocs=2, join=True)

    def test_two_rank_validation_raises_on_every_rank(self) -> None:
        with TemporaryDirectory() as directory:
            address = (Path(directory) / "rendezvous").as_uri()
            mp.spawn(run_validation, args=(address,), nprocs=2, join=True)
