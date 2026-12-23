<div align="center">

# Robust3R

**Degradation-Robust Feed-Forward 3D Reconstruction**

[Project Website](https://polyu-vclab.github.io/Robust3R/) · [arXiv](https://arxiv.org/abs/2612.37177) · [Citation](https://polyu-vclab.github.io/Robust3R/#citation)

</div>

Robust3R jointly recovers camera motion, dense scene geometry, and restored video from degraded input frames in a single forward pass. It couples a Pi3-based geometry backbone with video-restoration features, and learns from paired clean and degraded videos without ground-truth camera poses or depth.

The method has three progressive stages. **Cross-Quality Camera Distillation (CQCD)** transfers cross-view camera relations from clean inputs. **Restoration-Guided Depth Distillation (RGDD)** brings restoration features into geometric decoding to recover fine-grained structure. **Geometry-Guided Appearance Restoration (GGAR)** feeds confidence-aware geometry back into the restoration branch for geometry-consistent appearance.

## TODO

- [ ] Release model weights and inference instructions.
- [ ] Release evaluation code and results.
- [ ] Release training code and data preparation instructions.

## Acknowledgments

Robust3R builds on [Pi3](https://github.com/yyfz/Pi3) for geometry and SparkVSR for video restoration.
