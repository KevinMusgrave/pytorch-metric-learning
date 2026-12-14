# Release notes

## Unreleased

- Preserve SparseCentersRegularizer distances and gradients as class centers
  approach each other, including low-precision and autocast inputs. Zero and
  epsilon-clamped centers retain their existing cosine-based objective.
