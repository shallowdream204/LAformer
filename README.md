# Fast and Accurate Image Restoration and Generation with Rank Enhanced Linear Attention

Official PyTorch implementation of **LAformer**, presented in our ECCV 2026 paper, *Fast and Accurate Image Restoration and Generation with Rank Enhanced Linear Attention*.

[[Paper](https://arxiv.org/abs/2505.16157)] [[Pretrained Models](https://huggingface.co/shallowdream204/LAformer)] [[Visualization Results](https://huggingface.co/datasets/shallowdream204/LAformer_Visualization)]

## 🔍 Overview

Transformer-based image restoration methods benefit from global context modeling, but the quadratic complexity of self-attention makes high-resolution image processing expensive. LAformer builds on **Rank Enhanced Linear Attention (RELA)**, which augments linear attention with lightweight depthwise convolution to alleviate the low-rank limitation of vanilla linear attention.

LAformer combines linear attention and channel attention for effective global perception and uses a convolutional gated feed-forward network to improve local modeling. It avoids hardware-inefficient operations such as softmax and window shifting, enabling efficient processing of high-resolution images.

## 🏗️ Architecture

![LAformer architecture](assets/arch.png)

## 🧩 Supported Tasks and Configurations

Training configurations are provided in [`options/Train`](options/Train):

| Task / Dataset | Configuration |
| --- | --- |
| Multi-task restoration | `5task.yml` |
| Image dehazing | `CSD.yml`, `Dense-Haze.yml`, `Indoor.yml`, `NH-Haze.yml`, `O-Haze.yml`, `Outdoor.yml` |
| Defocus deblurring | `DPDD.yml`, `DPDD_dual.yml` |
| Motion deblurring | `Gopro.yml` |
| Low-light enhancement | `LOLv1.yml`, `LOLv2-Real.yml`, `LOLv2-Syn.yml` |
| Raindrop removal | `Raindrop.yml` |
| Image desnowing | `Snow100k.yml`, `SRRS.yml` |

## 🛠️ Installation

Clone the repository and enter the project directory:

```bash
git clone https://github.com/shallowdream204/LAformer.git
cd LAformer
```

Install a PyTorch build compatible with your CUDA environment, then install the required Python packages:

```bash
pip3 install matplotlib scikit-learn scikit-image opencv-python yacs joblib natsort h5py tqdm
pip3 install einops gdown addict future lmdb numpy pyyaml requests scipy tb-nightly yapf lpips fvcore pytorch_msssim
```

The same dependencies can also be installed with:

```bash
bash install.sh
```

## 🤗 Pretrained Models

All pretrained checkpoints are available from our [Hugging Face model repository](https://huggingface.co/shallowdream204/LAformer).

Download the checkpoint for the desired restoration task and pass its local path to `--weights` during inference.

## 📁 Data Preparation

Training uses paired low-quality and ground-truth images. Before training, edit the selected YAML configuration and set:

```yaml
datasets:
  train:
    dataroot_lq: /path/to/training/low_quality
    dataroot_gt: /path/to/training/ground_truth
  val:
    dataroot_lq: /path/to/validation/low_quality
    dataroot_gt: /path/to/validation/ground_truth
```

Other settings, including the number of GPUs, batch size, number of workers, and optimization schedule, can also be adjusted in the YAML file.

## 🚀 Training

The following example trains the raindrop-removal model on eight GPUs:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
python3 -m torch.distributed.launch \
  --nproc_per_node=8 \
  --master_port=1234 \
  basicsr/train.py \
  -opt options/Train/Raindrop.yml \
  --launcher pytorch
```

Alternatively, use the provided training script:

```bash
bash train.sh options/Train/Raindrop.yml
```

Replace `Raindrop.yml` with the configuration for the target task. Make sure that `num_gpu` in the configuration and `--nproc_per_node` match the number of GPUs being used.

## 📊 Evaluation

Place the input images in one directory. The inference script reads `.png` and `.jpg` files directly from that directory and writes restored images to the result directory.

```bash
python3 test.py \
  --input_dir /path/to/input/images \
  --result_dir ./results \
  --weights /path/to/weights.pth \
  --yaml options/Train/Raindrop.yml
```

Use the YAML configuration corresponding to the selected checkpoint. Inference requires a CUDA-capable GPU in the current implementation.

To obtain quantitative evaluation results, please follow the task-specific evaluation protocols provided by the following repositories:

- [Restormer](https://github.com/swz30/Restormer)
- [FocalNet](https://github.com/c-yn/FocalNet)
- [Histoformer](https://github.com/sunshangquan/Histoformer)
- [Retinexformer](https://github.com/caiyuanhao1998/retinexformer)

Please select the appropriate evaluation method according to the restoration task and benchmark being evaluated.

## 🖼️ Visualization Results

Visualization results for all evaluated tasks can be downloaded from the [LAformer Visualization dataset](https://huggingface.co/datasets/shallowdream204/LAformer_Visualization).

## 📝 Citation

If this work is useful for your research, please cite:

```bibtex
@inproceedings{ai2026fast,
  title     = {Fast and Accurate Image Restoration and Generation with Rank Enhanced Linear Attention},
  author    = {Ai, Yuang},
  booktitle = {ECCV},
  year      = {2026}
}
```

## 📄 License

This project is licensed under the [Apache License 2.0](LICENSE).
