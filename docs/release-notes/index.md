# Release notes

## Unreleased

- `HistogramLoss` constructs its positive and negative pair sets without enumerating
  all triplets, reducing index memory and computation while preserving the loss and
  gradients, including mined candidates and singleton classes.

## Released versions
