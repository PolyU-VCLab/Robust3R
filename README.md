<h1 align="center">Robust3R: Degradation-Robust<br>Feed-Forward 3D Reconstruction</h1>

<p align="center">
  <strong>Kai Guan</strong><sup>1,2</sup>,
  <strong>Shuangkang Fang</strong><sup>2</sup>,
  <strong>Pengfei Wang</strong><sup>1</sup>,
  <strong>Wentao Zhu</strong><sup>2,*</sup>,
  <strong>Lei Zhang</strong><sup>1,*</sup>
  <br>
  <sup>1</sup> The Hong Kong Polytechnic University &nbsp;·&nbsp;
  <sup>2</sup> Eastern Institute of Technology, Ningbo
  <br>
  <sub>* Corresponding authors</sub>
</p>

<p align="center">
  <a href="https://ka1guan.github.io/Robust3R/"><img src="https://img.shields.io/badge/Project_Page-941933?style=flat&amp;logo=googlechrome&amp;logoColor=white" alt="Project Website"></a>
  <a href="https://ka1guan.github.io/Robust3R/#demo"><img src="https://img.shields.io/badge/Interactive_Demo-0f766e?style=flat&amp;logo=threedotjs&amp;logoColor=white" alt="Interactive Demo"></a>
  <a href="https://ka1guan.github.io/Robust3R/#results"><img src="https://img.shields.io/badge/Results-334155?style=flat&amp;logo=chartdotjs&amp;logoColor=white" alt="Results"></a>
  <a href="https://huggingface.co/VCLab-PolyU/Robust3R"><img src="https://img.shields.io/badge/Weights-Hugging_Face-f5b72e?style=flat&amp;logo=huggingface&amp;logoColor=white" alt="Hugging Face weights"></a>
  <a href="#citation"><img src="https://img.shields.io/badge/Citation-855812?style=flat&amp;logo=latex&amp;logoColor=white" alt="Citation"></a>
</p>

> **TL;DR.** Robust3R reduces camera drift and reconstructs coherent 3D surfaces under real-world degradations while maintaining comparable accuracy on clean videos.

## Overview

Robust3R combines video restoration and 3D reconstruction to recover camera motion, dense scene geometry, and restored frames from a degraded video in a single forward pass.

<p align="center">
  <img src="assets/method.png" width="100%" alt="The three training stages and the single-pass inference path of Robust3R.">
</p>

## Installation

Use Python 3.11 and install CUDA-enabled PyTorch and matching torchvision. The release was tested with PyTorch 2.8 and torchvision 0.23.

```bash
python -m pip install -r requirements.txt
hf download JiongzeYu/SparkVSR --local-dir checkpoints/SparkVSR
```

The entry points download the required stage checkpoints into the Hugging Face cache. If the model repository is private, authenticate with `hf auth login` with read access. Use `--pi3-pretrained` with a Pi3 Hub ID or a local model directory, and pass the SparkVSR snapshot directory as `--spark-checkpoint`. Local stage weights can be selected with `--cqcd-checkpoint`, `--rgdd-checkpoint`, and, for appearance restoration, `--ggar-checkpoint`. [Robust3R checkpoints](https://huggingface.co/VCLab-PolyU/Robust3R)

## Inference

Pass nine RGB images in filename order to `test.py`. It writes camera poses, local points, depth and confidence to `geometry.npz`, the frame order and letterbox transforms to `frames.json`, and the restored RGB images to `restored/`.

```bash
python test.py \
  --images /path/to/nine_frames \
  --output outputs/clip \
  --pi3-pretrained yyfz233/Pi3 \
  --spark-checkpoint checkpoints/SparkVSR
```

To visualize a video in Viser, use `python demo.py --video /path/to/clip.mp4 --frame-step 5 --output outputs/clip` with the same backbone options. The viewer opens at `http://127.0.0.1:8080`. To reopen saved results, run `python demo.py --predictions outputs/clip`.

## Simulated test data

`prepare_test_data.py` applies the RealBasicVSR-style compound degradation used for evaluation. It preserves the input frame names, order, and resolution, symlinks the available ground truth from the HQ tree, and records each sequence's deterministic seed in `manifest.json`. It requires FFmpeg with `libx264` on PATH. Keep the FFmpeg, NumPy, and OpenCV versions fixed when comparing encoded pixels across machines.

Point `--input-root` at the prepared HQ tree for the dataset. The script takes the selected evaluation frames as input, so prepare the dataset split and sampling before applying the degradation.

| `--dataset` | RGB path relative to the HQ root |
| --- | --- |
| `scannet` | `<scene>/color_90/*.jpg` |
| `sintel` | `final/<sequence>/*.png` inside `training` |
| `kitti-pose` | `sequences/<window>/image_2/*.png` for prepared 32-frame windows |
| `kitti-depth` | `image_gathered/<sequence>/*.png` |
| `tum-dynamics` | `<sequence>/rgb_official90/*.png` |

```bash
python prepare_test_data.py \
  --dataset scannet \
  --input-root /path/to/scannet_test100_hq \
  --output-root outputs/scannet_lq \
  --scenes scene0782_00
```

Omit `--scenes` to process all sequences in the prepared input tree. The output directory must be new.

## Evaluation

`evaluate_scannet.py` evaluates Stage II on prepared ScanNet scenes containing 90 RGB frames, `pose_90.txt` with one row-major camera-to-world matrix per frame, and millimeter PNG depth in `depth_90/`. It reports ATE and adjacent-frame RPE after Sim(3) alignment, and AbsRel, RMSE, and δ accuracies after a per-sequence depth scale-and-shift fit. The JSON includes per-scene results and aggregate metrics.

```bash
python evaluate_scannet.py \
  --root outputs/scannet_lq \
  --output outputs/scannet_lq_metrics.json \
  --pi3-pretrained yyfz233/Pi3 \
  --spark-checkpoint checkpoints/SparkVSR
```

Use the prepared HQ directory as `--root` to evaluate clean inputs. To make a short check on one scene, pass `--scene scene0782_00 --frame-step 5 --frame-count 9`. [Paper results](https://ka1guan.github.io/Robust3R/#results)

## TODO

- [ ] Release training code and data preparation instructions.

## Citation

The year and arXiv ID are placeholders until the preprint is available.

```bibtex
@misc{guanRobust3R,
  title = {{Robust3R}: Degradation-Robust Feed-Forward 3D Reconstruction},
  author = {Guan, Kai and Fang, Shuangkang and Wang, Pengfei and
            Zhu, Wentao and Zhang, Lei},
  year = {YYYY},
  eprint = {YYMM.NNNNN},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV}
}
```

## Acknowledgments

Robust3R builds on [Pi3](https://github.com/yyfz/Pi3) for geometry and SparkVSR for video restoration.
