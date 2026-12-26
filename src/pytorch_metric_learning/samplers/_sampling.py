from collections.abc import Hashable, Iterator, Sequence

import numpy as np
import torch
from torch import Tensor

from ..types import DatasetLabels


def as_label_list(labels: DatasetLabels) -> list[Hashable]:
    if isinstance(labels, (Tensor, np.ndarray)):
        if labels.ndim != 1:
            raise ValueError("labels must be one-dimensional")
        if isinstance(labels, Tensor):
            return labels.tolist()
        return np.asarray(labels).tolist()
    return list(labels)


def grouped_indices(labels: Sequence[Hashable]) -> dict[Hashable, list[int]]:
    groups: dict[Hashable, list[int]] = {}
    for index, label in enumerate(labels):
        groups.setdefault(label, []).append(index)
    return groups


def indices_by_label(labels: Sequence[Hashable]) -> dict[Hashable, Tensor]:
    return {
        label: torch.tensor(indices)
        for label, indices in grouped_indices(labels).items()
    }


def shuffled[T](items: Sequence[T], generator: torch.Generator | None) -> list[T]:
    order = torch.randperm(len(items), generator=generator).tolist()
    return [items[i] for i in order]


class Rotation[T]:
    def __init__(self, items: Sequence[T], generator: torch.Generator | None) -> None:
        self.items = items
        self.generator = generator
        self.pending: list[T] = []

    def take(self, size: int) -> list[T]:
        if len(self.items) == 1:
            return [self.items[0]] * size
        taken: list[T] = []
        while len(taken) < size:
            if not self.pending:
                self.pending = shuffled(self.items, self.generator)
                if 0 < len(taken) < len(self.items):
                    self.pending.sort(key=set(taken).__contains__, reverse=True)
            taken.append(self.pending.pop())
        return taken


def choose(indices: Tensor, size: int, generator: torch.Generator | None) -> Tensor:
    if size == 1:
        return indices[torch.randint(len(indices), (1,), generator=generator)]
    if size == 2 and len(indices) >= 1024:
        first = torch.randint(len(indices), (1,), generator=generator)
        second = torch.randint(len(indices) - 1, (1,), generator=generator)
        positions = torch.cat((first, second + (second >= first)))
        return indices[positions]
    if len(indices) >= size:
        return indices[torch.randperm(len(indices), generator=generator)[:size]]
    return indices[torch.randint(len(indices), (size,), generator=generator)]


def _distinct_class_pairs(
    classes: int, size: int, generator: torch.Generator | None
) -> Iterator[tuple[int, int]]:
    for start in range(0, size, 1024):
        count = min(1024, size - start)
        first = torch.randint(classes, (count,), generator=generator)
        second = torch.randint(classes - 1, (count,), generator=generator)
        second = second + (second >= first)
        yield from zip(first.tolist(), second.tolist(), strict=True)
