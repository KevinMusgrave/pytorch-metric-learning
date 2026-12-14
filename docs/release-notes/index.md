# Release notes

## Unreleased

- `AccuracyCalculator` preserves float64 query or reference embeddings when
  the other set is integral. Integer coordinates convert directly to the
  selected common dtype, preserving exact values representable in float64.

## Releases
