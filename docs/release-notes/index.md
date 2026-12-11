# Release notes

## Unreleased

- `MultiSimilarityMiner` finds per-anchor extrema without sorting the full
  candidate matrices. Explicit candidate masks also prevent large finite scores
  from selecting padding sentinels as pairs. Outputs now follow anchor/reference
  index order. Fixed-seed selections with `tuples_per_anchor` may therefore differ
  from earlier versions.

## Released versions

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
