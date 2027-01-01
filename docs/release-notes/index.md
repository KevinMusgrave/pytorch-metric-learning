# Release notes

## Unreleased

- `NCALoss` no longer counts an anchor's own stored copy as a positive inside
  `CrossBatchMemory`, or inside `DistributedLossWrapper` with
  `objective="local_anchor"`. The copy is at distance zero, so it hid the other
  references: the loss and its gradient approached zero as `softmax_scale` grew.
  Loss values under both wrappers change.
- `NCALoss` and `MultipleLosses` accept
  [`self_idx`](../losses.md#references-that-contain-the-embeddings), the row of
  `ref_emb` that holds each embedding's own copy.

## Releases

- [3.0.8](3.0.8.md)
- [3.0.7](3.0.7.md)
- [3.0.6](3.0.6.md)
- [3.0.5](3.0.5.md)
- [3.0.4](3.0.4.md)
- [3.0.3](3.0.3.md)
- [3.0.2](3.0.2.md)
- [3.0.1](3.0.1.md)
- [3.0.0](3.0.0.md)
- [3.0.0rc5 (preview)](3.0.0rc5.md)
- [3.0.0rc4 (preview)](3.0.0rc4.md)
- [3.0.0rc3 (preview)](3.0.0rc3.md)
- [3.0.0rc2 (preview)](3.0.0rc2.md)
- [3.0.0rc1 (preview)](3.0.0rc1.md)

Version 2 releases are listed on
[GitHub releases](https://github.com/KevinMusgrave/pytorch-metric-learning/releases),
and the [version 2 documentation](https://kevinmusgrave.github.io/pytorch-metric-learning/v2/)
remains available.
