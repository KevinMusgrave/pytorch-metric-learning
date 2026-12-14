# Release notes

## Unreleased

- Avoid repeated AngularMiner normalization when dense triplets reuse the same
  embedding rows. Sparse supplied triplets retain normalization of only their
  selected rows, and returned tuple ordering is unchanged.
