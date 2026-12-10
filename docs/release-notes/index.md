# Release notes

## Unreleased InstanceLoss precision

- `InstanceLoss` scales similarities and computes cross-entropy in float32 for
  float16 and bfloat16 matrices, retaining that precision through reduction.
  This preserves small losses and gradients at the default gamma and prevents
  intermediate overflow for large scales. Float32 and float64 retain their
  existing precision and the label mapping is unchanged.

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
