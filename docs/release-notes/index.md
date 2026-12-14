# Release notes

## Unreleased

Version 2 releases are listed on
[GitHub releases](https://github.com/KevinMusgrave/pytorch-metric-learning/releases),
and the [version 2 documentation](https://kevinmusgrave.github.io/pytorch-metric-learning/v2/)
remains available.

## Unreleased sampler fixes

- `HierarchicalSampler` preserves distinct large integer IDs in Python label
  rows. Rounding the IDs could previously shorten batches or eliminate all
  batches when two super classes collapsed into one.
