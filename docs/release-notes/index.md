# Release notes

## Unreleased

- `MultiSimilarityMiner` finds per-anchor extrema without sorting the full
  candidate matrices. Explicit candidate masks also prevent large finite scores
  from selecting padding sentinels as pairs. Outputs now follow anchor/reference
  index order. Fixed-seed selections with `tuples_per_anchor` may therefore differ
  from earlier versions.

## Released versions
