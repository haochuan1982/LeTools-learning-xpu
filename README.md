# LeTools-Learning on Intel XPU

Training the LET-KUAVO VLA (`lingbot-vla-v2`) model on Intel Arc GPUs (XPU) with PyTorch, and running inference on Intel Arc GPUs with the checkpoint trained there.

This repository pins [LeTools-Learning](https://github.com/LejuRobotics/LeTools-Learning) as a submodule and applies two patches:

- `0001-train-enable.patch` enables training on the Intel XPU backend.
- `0002-inference-enable.patch` enables inference on the Intel XPU backend (device-agnostic seeding, device selection, and synchronization/timing in `deploy/lingbot_vla_v2_policy.py`, plus client/server settings in `configs/deploy/deploy.yaml`).

## 1. Training

### Tested Environment

| Component | Details |
| --- | --- |
| OS | Ubuntu 24.04.4 |
| CPU | Intel 12th Gen Core (not required; training runs mostly on the GPU, so other CPUs should work) |
| Memory | 32 GB |
| GPU | Intel Arc Pro B70 |

### 1.1 Clone and Apply the Patch

```bash
git clone https://github.com/haochuan1982/LeTools-learning-xpu.git
cd LeTools-learning-xpu

git submodule update --init --remote LeTools-Learning
cd LeTools-Learning
git am ../0001-train-enable.patch
# Only needed for inference (section 2); can be applied now or later
git am ../0002-inference-enable.patch
```

### 1.2 Install Miniforge and Create the Environment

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

### 1.3 Install the Intel GPU Driver and Deep Learning Essentials

Install the Intel GPU driver and the Intel Deep Learning Essentials, then set up PyTorch for XPU, following the official guides:

- Intel GPU driver / Deep Learning Essentials: https://dgpu-docs.intel.com/installation-guides/index.html
- PyTorch XPU getting started: https://docs.pytorch.org/docs/2.14/notes/get_start_xpu.html

### 1.4 Install `lingbot-vla-v2`

```bash
cd kuavo_model/external_models/lingbot-vla-v2

pip install -r requirements-xpu.txt --extra-index-url https://download.pytorch.org/whl/xpu
pip install -e . --no-deps
```

### 1.5 Download Model Weights

From the `lingbot-vla-v2` directory, download the required models with the Hugging Face CLI:

```bash
hf download LejuRobotics/LET-KUAVO-VLA-1.0-models --force-download --local-dir ./LET-KUAVO-VLA-1.0-models
hf download Qwen/Qwen3-VL-4B-Instruct           --force-download --local-dir ./Qwen3-VL-4B-Instruct
hf download Ruicheng/moge-2-vitb-normal          --force-download --local-dir ./moge-2-vitb-normal
hf download robbyant/lingbot-vla-v2-6b           --force-download --local-dir ./lingbot-vla-v2-6b
```

> Some models may be gated. Run `hf auth login` first if a download requires authentication.

### 1.6 Configure Paths

Edit `configs/vla/kuavo/kuavo_real.yaml` and point the model, tokenizer, dataset, and
depth/video checkpoint paths at the locations you downloaded in 1.5. The example below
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

### 1.7 Training

Compute normalization statistics, then start training:

```bash
# Compute dataset normalization stats
PYTHONPATH=$PWD bash train.sh scripts/compute_norm_stats.py ./configs/vla/kuavo/kuavo_real.yaml

# Train the VLA model
PYTHONPATH=$PWD bash train.sh tasks/vla/train_lingbotvla.py ./configs/vla/kuavo/kuavo_real.yaml
```

## 2. Inference with the Intel Arc Trained Checkpoint

Inference runs as three processes on two hosts:

| Process | Role | Host |
| --- | --- | --- |
| `deploy.py` | Launches the MuJoCo simulator (in the Leju container), which publishes joint states, camera images, depth and gripper state as ROS topics | Ubuntu 20.04 + ROS1 Noetic |
| `kuavo_deploy/eval.py` | Subscribes to those topics, converts observations to LeRobot style, and sends them to `kuavo_server` | Same host as `deploy.py` |
| `kuavo_server/launch.py` | Loads the Intel Arc trained checkpoint on the XPU and returns actions | Ubuntu 24.04 + Intel Arc GPU |

The split exists because the Intel dGPU driver is only supported on newer Ubuntu releases such as 24.04, while the ROS1 side needs Ubuntu 20.04. The two hosts talk over the network (`server_host` / `server_port`).

Inference uses these files produced by training, all under `kuavo_model/external_models/lingbot-vla-v2` of the `LeTools-Learning` checkout:

| Item | Path |
| --- | --- |
| Trained checkpoint | `output/kuavo_lingbotvla_v2_depth/checkpoints/` (use a `global_step_<N>/hf_ckpt` folder) |
| Train config | `configs/vla/kuavo/kuavo_real.yaml` |
| Normalization stats | `assets/norm_stats/kuavo.json` |
| Tokenizer / VLM | `Qwen3-VL-4B-Instruct` (downloaded in 1.5) |

### 2.1 Deploy `kuavo_server` (Ubuntu 24.04, Intel Arc, PyTorch + XPU)

1. Set up the environment by completing 1.1–1.4 above (including `0002-inference-enable.patch`).

2. Edit `configs/server/launcher.yaml` (in the `LeTools-Learning` root), in the `lingbotvla2` adapter entry. Example:

   ```diff
    adapter: lingbot_vla_v2
    env:
      mode: conda
   -  conda_env: lingbotvla2
   +  conda_env: letools
    args:
   -  checkpoint: /path/to/lingbot-vla-v2/hf_ckpt/model
   -  training_config_path: ""
   -  qwen3vl_path: /path/to/Qwen3-VL-4B-Instruct
   -  robot_norm_path: /path/to/kuavo_norm.json
   +  checkpoint: <LeTools-Learning>/kuavo_model/external_models/lingbot-vla-v2/output/kuavo_lingbotvla_v2_depth/checkpoints/global_step_40000/hf_ckpt   # required: folder containing *.safetensors
   +  training_config_path: <LeTools-Learning>/kuavo_model/external_models/lingbot-vla-v2/configs/vla/kuavo/kuavo_real.yaml
   +  qwen3vl_path: <your above Qwen3-VL-4B-Instruct folder>/Qwen3-VL-4B-Instruct
   +  robot_norm_path: <LeTools-Learning>/kuavo_model/external_models/lingbot-vla-v2/assets/norm_stats/kuavo.json   # required
      robot_config_path: ""    # empty -> kuavo_server/configs/lingbotvla_v2/kuavo.yaml
      which_arm: both
   ```

   Replace `<LeTools-Learning>` with the absolute path of your checkout, and `global_step_40000` with the step you want to serve.

3. Start the server:

   ```bash
   conda activate letools
   python kuavo_server/launch.py lingbotvla2
   ```

### 2.2 Deploy `eval.py` (Ubuntu 20.04, ROS1 Noetic)

1. Set up the environment:

   ```bash
   git clone https://github.com/haochuan1982/LeTools-learning-xpu.git
   cd LeTools-learning-xpu

   git submodule update --init --remote LeTools-Learning
   cd LeTools-Learning
   git am ../*.patch

   # Install Miniforge
   wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
   bash Miniforge3-Linux-x86_64.sh -b -p $HOME/miniforge3
   $HOME/miniforge3/bin/conda init bash
   # Restart your shell (or `source ~/.bashrc`) so `conda` is on PATH.

   # Create and activate the environment
   conda create -n letools python=3.12
   conda activate letools
   ```

2. Edit `configs/deploy/deploy.yaml`:

   ```yaml
   inference:
     policy_type: client       # external model server; pretrained_path is ignored
     server_host: <your kuavo_server host ip>   # IP/hostname of the 24.04 host running kuavo_server
     server_port: 5555         # must match the server port
     api_token: ""             # must match the server api_token (empty = no auth)
   ```

   `0002-inference-enable.patch` already sets simulation defaults (`inference_env: sim`, `platform_type: "4pro"`, `eef_type: rq2f85`, `image_size: [640, 480]`, `camera_encoding: jpeg`). For a real robot, change them as described in the comments of that file.

3. Run `eval.py` (after the simulator in 2.3 is up, with `kuavo_server` running):

   ```bash
   python kuavo_deploy/eval.py
   ```

### 2.3 Launch the Simulator (same host as `eval.py`)

1. Follow the 仿真推理 (simulation inference) section of the official guide to set up the container: https://www.letools.lejurobot.com/docs.html#tutorials/inference.md

2. On the host shell, allow the container to open GUI windows, then enter the container:

   ```bash
   xhost +local:root
   docker exec -it <container name> zsh
   ```

3. Inside the container shell, start MuJoCo:

   ```bash
   python3 deploy.py
   ```

## Notes

- All commands in sections 1.4–1.7 are run from `LeTools-Learning/kuavo_model/external_models/lingbot-vla-v2`.
- The XPU-specific dependencies live in `requirements-xpu.txt`, added by `0001-train-enable.patch`.
- The XPU inference changes live in `deploy/lingbot_vla_v2_policy.py` and `configs/deploy/deploy.yaml`, added by `0002-inference-enable.patch`.
- Section 2 commands for `kuavo_server` and `eval.py` run from the `LeTools-Learning` repository root.
