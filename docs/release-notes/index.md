# Release notes

## Unreleased

- With `ref_includes_query=True`, [`AccuracyCalculator`](../accuracy_calculation.md#getting-accuracy)
  raises `ValueError` for a short reference or a prefix whose embeddings or
  labels differ even slightly from the query. Previously, a nearly equal label
  could cause a query with a valid neighbor to be excluded from the metrics.
- `RegularFaceRegularizer` no longer raises `RuntimeError` under float16 or
  bfloat16 autocast with float32 class weights or embeddings.

## Releases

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
