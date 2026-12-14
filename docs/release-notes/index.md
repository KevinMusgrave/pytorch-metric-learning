# Release notes

## Unreleased

## Unreleased evaluation fixes

- `select_threshold` preserves the ordering of integer metric values and
  excludes undefined candidates even when the best valid score is negative
  infinity.

## Earlier versions

## Unreleased intrinsic loss performance

- `ManifoldLoss(lambda_c=0)` solves only for the proxy affinity columns and
  avoids computing the disabled context term.

## Earlier releases

Version 2 releases are listed on
[GitHub releases](https://github.com/KevinMusgrave/pytorch-metric-learning/releases),
and the [version 2 documentation](https://kevinmusgrave.github.io/pytorch-metric-learning/v2/)
remains available.

## Unreleased sampler fixes

- `HierarchicalSampler` preserves distinct large integer IDs in Python label
  rows. Rounding the IDs could previously shorten batches or eliminate all
  batches when two super classes collapsed into one.
