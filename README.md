# LeTools-Learning on Intel XPU

Training the LET-KUAVO VLA (`lingbot-vla-v2`) model on Intel Arc GPUs (XPU) with PyTorch.

This repository pins [LeTools-Learning](https://github.com/LejuRobotics/LeTools-Learning) as a submodule and applies a patch (`0001-train-enable.patch`) that enables training on the Intel XPU backend.

## Tested Environment

| Component | Details |
| --- | --- |
| OS | Ubuntu 24.04.4 |
| CPU | Intel 12th Gen Core |
| Memory | 32 GB |
| GPU | Intel Arc Pro B70 |

## 1. Clone and Apply the Patch

```bash
git clone https://github.com/haochuan1982/LeTools-learning-xpu.git
cd LeTools-learning-xpu

git submodule update --init --remote LeTools-Learning
cd LeTools-Learning
git am ../0001-train-enable.patch
```

## 2. Install Miniforge and Create the Environment

```bash
# Install Miniforge
wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash Miniforge3-Linux-x86_64.sh -b -p $HOME/miniforge3
$HOME/miniforge3/bin/conda init bash
# Restart your shell (or `source ~/.bashrc`) so `conda` is on PATH.

# Create and activate the environment
conda create -n letools python=3.12
conda activate letools

pip install -U "huggingface_hub[cli]"
```

## 3. Install the Intel GPU Driver and Deep Learning Essentials

Install the Intel GPU driver and the Intel Deep Learning Essentials, then set up PyTorch for XPU, following the official guides:

- Intel GPU driver / Deep Learning Essentials: https://dgpu-docs.intel.com/installation-guides/index.html
- PyTorch XPU getting started: https://docs.pytorch.org/docs/2.14/notes/get_start_xpu.html

## 4. Install `lingbot-vla-v2`

```bash
cd kuavo_model/external_models/lingbot-vla-v2

pip install -r requirements-xpu.txt --extra-index-url https://download.pytorch.org/whl/xpu
pip install -e . --no-deps
```

## 5. Download Model Weights

From the `lingbot-vla-v2` directory, download the required models with the Hugging Face CLI:

```bash
hf download LejuRobotics/LET-KUAVO-VLA-1.0-models --force-download --local-dir ./LET-KUAVO-VLA-1.0-models
hf download Qwen/Qwen3-VL-4B-Instruct           --force-download --local-dir ./Qwen3-VL-4B-Instruct
hf download Ruicheng/moge-2-vitb-normal          --force-download --local-dir ./moge-2-vitb-normal
hf download robbyant/lingbot-vla-v2-6b           --force-download --local-dir ./lingbot-vla-v2-6b
```

> Some models may be gated. Run `hf auth login` first if a download requires authentication.

## 6. Configure Paths

Edit `configs/vla/kuavo/kuavo_real.yaml` and point the model, tokenizer, dataset, and
depth/video checkpoint paths at the locations you downloaded in step 5. The example below
uses absolute paths — adjust them to match your machine.

```diff
 model:
-  model_path: /path/to/pretain_ckpt/hf_ckpt
-  tokenizer_path: /path/to/Qwen3-VL-4B-Instruct
+  model_path: <your above LET-KUAVO-VLA-1.0-models folder>/LET-KUAVO-VLA-1.0-models/LET-KUAVO-VLA-1.0-models/model/hf_ckpt/
+  tokenizer_path: <your above Qwen3-VL-4B-Instruct folder>/Qwen3-VL-4B-Instruct
   post_training: true
   adanorm_time: true
   config_key: LingbotVLAV2Config

 data:
   datasets_type: vla
   data_name: kuavo
-  train_path: /path/to/your/kuavo_lerobot_v3
+  train_path: <your downloaded dataset path>/LET-KUAVO-VLA-1.0-Dataset/tasks/001-place-dumplings-into-tray/
   robot_config_root: configs/robot_configs

 train:
-      moge_path: /path/to/depth/moge2-vitb-normal.pt
-      morgbd_path: /path/to/depth/model.pt
+      moge_path:   <your above moge-2-vitb-normal folder>/moge-2-vitb-normal/model.pt
+      morgbd_path: <your above lingbot-vla-v2-6b folder>/lingbot-vla-v2-6b/depth/model.pt
       num_layers: 1
       num_heads: 4
       dim_head: 32

     video:
-      ckpt_path: /path/to/video-dino/teacher_step_10000.pth
-      config_path: /path/to/video-dino/config.yaml
+      ckpt_path: <your above lingbot-vla-v2-6b folder>/lingbot-vla-v2-6b/dino_video/teacher_step_10000.pth
+      config_path: <your above lingbot-vla-v2-6b folder>/lingbot-vla-v2-6b/dino_video/config.yaml
       attention_mode: flex_block_causal
```

## 7. Training

Compute normalization statistics, then start training:

```bash
# Compute dataset normalization stats
PYTHONPATH=$PWD bash train.sh scripts/compute_norm_stats.py ./configs/vla/kuavo/kuavo_real.yaml

# Train the VLA model
PYTHONPATH=$PWD bash train.sh tasks/vla/train_lingbotvla.py ./configs/vla/kuavo/kuavo_real.yaml
```

## Notes

- All commands in steps 4–7 are run from `LeTools-Learning/kuavo_model/external_models/lingbot-vla-v2`.
- The XPU-specific dependencies live in `requirements-xpu.txt`, added by `0001-train-enable.patch`.
