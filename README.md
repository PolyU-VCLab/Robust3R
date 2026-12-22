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
  <a href="https://huggingface.co/VCLab-PolyU/Robust3R"><img src="https://img.shields.io/badge/Model-Hugging_Face-f5b72e?style=flat&amp;logo=huggingface&amp;logoColor=white" alt="Hugging Face model"></a>
  <a href="#citation"><img src="https://img.shields.io/badge/Citation-855812?style=flat&amp;logo=latex&amp;logoColor=white" alt="Citation"></a>
</p>

> **TL;DR.** Robust3R reduces camera drift and reconstructs coherent 3D surfaces under real-world degradations while maintaining comparable accuracy on clean videos.

## Overview

Robust3R combines video restoration and 3D reconstruction to recover camera motion, dense scene geometry, and restored frames from a degraded video in a single forward pass.

<p align="center">
  <img src="assets/method.png" width="100%" alt="The three training stages and the single-pass inference path of Robust3R.">
</p>

## Quick Start

### 1. Installation

The following setup uses Python 3.11 and PyTorch 2.8 with CUDA 12.6. Inference requires a CUDA-capable GPU.

```bash
conda create -n robust3r python=3.11 -y
conda activate robust3r

python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126

git clone https://github.com/Ka1Guan/Robust3R.git
cd Robust3R
python -m pip install -r requirements.txt
```

### 2. Download model weights and sample videos

The demo automatically downloads the three Robust3R stage checkpoints and the Pi3 weights on first use. Download the SparkVSR weights and the paired ScanNet sample videos before running the demo. If the Robust3R Hub repository is private, first run `hf auth login` with a token that has read access.

```bash
hf download JiongzeYu/SparkVSR --local-dir checkpoints/SparkVSR
hf download VCLab-PolyU/Robust3R assets/lq.mp4 assets/hq.mp4 --revision paper-v1 --local-dir .
```

### 3. Run the demo

```bash
python demo.py \
  --video assets/lq.mp4 \
  --frame-step 5 \
  --output outputs/lq \
  --pi3-pretrained yyfz233/Pi3 \
  --spark-checkpoint checkpoints/SparkVSR
```

Open `http://127.0.0.1:8080` to explore the reconstructed point cloud. Use `assets/hq.mp4` and `--output outputs/hq` to reconstruct the paired clean video. To reopen saved results, run `python demo.py --predictions outputs/lq`.

Use a local directory with `--pi3-pretrained` for cached Pi3 weights. To use local Robust3R weights, pass `--cqcd-checkpoint`, `--rgdd-checkpoint`, and, for appearance restoration, `--ggar-checkpoint`. [Hugging Face model repository](https://huggingface.co/VCLab-PolyU/Robust3R)

## Inference on image sequences

Pass nine RGB images in filename order to `test.py`. It writes camera poses, local points, depth and confidence to `geometry.npz`, the frame order and letterbox transforms to `frames.json`, and the restored RGB images to `restored/`.

```bash
python test.py \
  --images /path/to/nine_frames \
  --output outputs/clip \
  --pi3-pretrained yyfz233/Pi3 \
  --spark-checkpoint checkpoints/SparkVSR
```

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

`evaluate_scannet.py` evaluates Stage II on the 100 held-out scenes `scene0707_00` through `scene0806_00`. Each scene contains 90 ordered RGB frames in `color_90/`, a row-major camera-to-world matrix per frame in `pose_90.txt`, and millimeter PNG depth in `depth_90/`. It reports ATE and adjacent-frame RPE after Sim(3) alignment, and AbsRel, RMSE, and δ accuracies after a per-sequence depth scale-and-shift fit. The JSON includes per-scene results and aggregate metrics.

```bash
python evaluate_scannet.py \
  --root outputs/scannet_lq \
  --output outputs/scannet_lq_metrics.json \
  --pi3-pretrained yyfz233/Pi3 \
  --spark-checkpoint checkpoints/SparkVSR
```

Use the prepared HQ directory as `--root` to evaluate clean inputs. For the LQ table values, use the original degraded frames. Regenerating LQ with a different FFmpeg or OpenCV build can change the decoded pixels and scores.

The archived run for Tables S18–S19 used an absolute-error scale-and-shift fit on valid ScanNet depth below 10 m. The evaluator defaults to this setting. Pass `--depth-alignment least-squares` for the alignment described in Appendix B.2. For a short check on one scene, pass `--scene scene0782_00 --frame-step 5 --frame-count 9`. [Paper results](https://ka1guan.github.io/Robust3R/#results)

The release was checked on all 100 ScanNet scenes per condition, using 90 frames per scene and the archived RGB inputs. The eight geometry metrics in Tables S16–S19 differed from the archived aggregates by less than 0.00005.

| Input | Paper ATE (m) | Release ATE (m) | Paper AbsRel | Release AbsRel |
| --- | ---: | ---: | ---: | ---: |
| LQ | 0.0573 | 0.0573 | 0.0580 | 0.0580 |
| HQ | 0.0308 | 0.0308 | 0.0189 | 0.0189 |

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
