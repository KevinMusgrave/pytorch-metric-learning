# Release notes

## Unreleased

- FastAPLoss accumulates low-precision histograms in float32, preserving finite
  losses and gradients when positive-bin counts overflow their original dtype.
  Nonempty float16 and bfloat16 losses retain float32 through reduction;
  float64 distance matrices retain their precision.

- Preserve `RankNContrastLoss` values and gradients for large common similarity or
  distance offsets, including overflow caused solely by that offset at small
  temperatures.

## Released versions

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
