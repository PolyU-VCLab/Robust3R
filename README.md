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
  <a href="https://polyu-vclab.github.io/Robust3R/"><img src="https://img.shields.io/badge/Project_Page-941933?style=flat&amp;logo=googlechrome&amp;logoColor=white" alt="Project Website"></a>
  <a href="https://polyu-vclab.github.io/Robust3R/#demo"><img src="https://img.shields.io/badge/Interactive_Demo-0f766e?style=flat&amp;logo=threedotjs&amp;logoColor=white" alt="Interactive Demo"></a>
  <a href="https://huggingface.co/VCLab-PolyU/Robust3R"><img src="https://img.shields.io/badge/Model-Hugging_Face-f5b72e?style=flat&amp;logo=huggingface&amp;logoColor=white" alt="Hugging Face model"></a>
  <a href="https://arxiv.org/abs/2612.37177"><img src="https://img.shields.io/badge/arXiv-2612.37177-b31b1b?style=flat&amp;logo=arxiv&amp;logoColor=white" alt="arXiv:2612.37177"></a>
</p>

> **TL;DR.** Robust3R reduces camera drift and reconstructs coherent 3D surfaces under real-world degradations while maintaining comparable accuracy on clean videos.

## 📌 TODO

- [ ] Release training code.

## 🎬 Overview

Robust3R combines video restoration and 3D reconstruction to recover camera motion, dense scene geometry, and restored frames from a degraded video in a single forward pass.

<p align="center">
  <img src="assets/method.png" width="100%" alt="The three training stages and the single-pass inference path of Robust3R.">
</p>

## 🚀 Quick Start

### 1. Installation

The following setup uses Python 3.11 and PyTorch 2.8 with CUDA 12.6. Inference requires a CUDA-capable GPU.

```bash
conda create -n robust3r python=3.11 -y
conda activate robust3r

python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126

git clone https://github.com/PolyU-VCLab/Robust3R.git
cd Robust3R
python -m pip install -r requirements.txt
```

### 2. Run the demo

The repository includes paired ScanNet videos in `assets/`. The first run downloads and caches the pretrained weights from Hugging Face. If the Robust3R Hub repository is private, first run `hf auth login` with a token that has read access. The demo uses the first nine consecutive frames by default.

```bash
python demo.py --video assets/lq.mp4 --output outputs/lq
```

Use `assets/hq.mp4` and `--output outputs/hq` to reconstruct the paired clean video. To reopen saved results, run `python demo.py --predictions outputs/lq`.

## 🧠 Inference

### 1. Download pretrained weights

Download the weights used in the paper into the Hugging Face cache.

```bash
hf download yyfz233/Pi3 config.json model.safetensors \
  --revision ae722e7039287d0c8fde9f11f197f804f44b510c
hf download JiongzeYu/SparkVSR --revision ec23be78e9f28c4433f61ec737ce6e17559cda90 \
  --include 'model_index.json' 'scheduler/*' 'text_encoder/*' 'tokenizer/*' 'transformer/*' 'vae/*'
hf download VCLab-PolyU/Robust3R S1_cqcd.pth S2_rgdd.pth S3_ggar.pth --revision paper-v1
```

Alternatively, run the one-step downloader. Both options use the same cache, which the inference command reads automatically.

```bash
python test.py --download-weights
```

### 2. Prepare data

The paper uses [ScanNet](https://github.com/ScanNet/ScanNet), [KITTI](https://www.cvlibs.net/datasets/kitti/), [Sintel](https://sintel.is.tue.mpg.de/), and [TUM-dynamics](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) for simulated degradation, and [RealVSR](https://github.com/IanYeung/RealVSR) and [MVSR4×](https://github.com/HITRainer/EAVSR) for real paired inputs.

`prepare_test_data.py` applies the paper's simulated degradation with fixed seeds. For ScanNet, point it at the official `scans_test` directory containing `<scene>/<scene>.sens`. The script extracts 90 frames per scene, prepares their pose and depth annotations, and generates the LQ inputs.

```bash
conda install -y -c conda-forge 'ffmpeg=8.0.1=gpl_*'
python prepare_test_data.py --dataset scannet --input-root /path/to/scans_test --output-root data/scannet_lq
```

### 3. Run inference

```bash
python test.py --dataset scannet --input-root data/scannet_lq --output outputs/scannet_lq.json
```

This runs Stage II and reports the pose and depth metrics in the ScanNet columns of Tables F.16–F.19. The same command accepts a prepared HQ root. For exact comparison with the LQ tables, use the archived LQ frames, since FFmpeg and OpenCV builds can change the regenerated pixels.

**ScanNet depth alignment.** The default `--depth-alignment archived` follows Appendix B.2 and Tables F.18–F.19. It uses Adam to fit one scale and shift per sequence by minimizing the sum of absolute depth errors (L1) over pixels with reference depth in (0, 10 m).

## 📧 Contact

If you have any questions, feel free to contact: kai11.guan@connect.polyu.hk

## 🤝 Acknowledgments

Robust3R builds on [Pi3](https://github.com/yyfz/Pi3) for geometry and [SparkVSR](https://github.com/taco-group/SparkVSR) for video restoration.


## 📝 Citation

```bibtex
@misc{guan2026robust3rdegradationrobustfeedforward3d,
  title = {{Robust3R}: Degradation-Robust Feed-Forward 3D Reconstruction},
  author = {Kai Guan and Shuangkang Fang and Pengfei Wang and
            Wentao Zhu and Lei Zhang},
  year = {2026},
  eprint = {2612.37177},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2612.37177}
}
```
