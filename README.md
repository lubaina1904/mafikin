## Ship Rust & Crack Segmentation with SAM 2

This repo shows how to use Meta's **SAM 2 (Segment Anything Model 2)** to segment **cracks and rust** on a ship hull image (or any other image), and highlight them in an output overlay.

Under the hood it:

- Uses **SAM 2 automatic mask generation** to get candidate segments.
- Applies simple **color + shape heuristics** to classify each segment as:
  - **Rust** (orange/brown, reasonably saturated regions).
  - **Cracks** (dark, elongated regions).
- Renders an overlay where:
  - **Rust** is highlighted in **orange**.
  - **Cracks** are highlighted in **red**.

> **Note**: This is a simple prototype built on top of SAM 2. It is not a certified inspection tool, but a starting point you can tune for your own data.

---

## 1. Prerequisites

- **Python**: 3.10 or newer.
- **GPU (recommended)**: NVIDIA GPU with CUDA supported by PyTorch.
  - The script *can* run on CPU, but SAM 2 will be **very slow**.
- **Git** and **pip** installed.

SAM 2 itself requires:

- `torch>=2.5.1`
- `torchvision>=0.20.1`
- A working CUDA toolchain for the custom CUDA kernel (on GPU machines).

For full details, see the official SAM 2 README:  
[`facebookresearch/sam2`](https://github.com/facebookresearch/sam2).

---

## 2. Setup (local environment)

From your terminal:

```bash
cd /Users/aina/Downloads/mafkin

# (Optional but recommended) Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Upgrade pip
pip install --upgrade pip

# Install Python dependencies, including SAM 2 from GitHub
pip install -r requirements.txt
```

This will:

- Install `torch`, `torchvision`, `opencv-python`, `matplotlib`, `numpy`, `huggingface-hub`.
- Install **SAM 2** directly from the official GitHub repo via `git+https://github.com/facebookresearch/sam2.git`.

> **If PyTorch install fails**: follow the official instructions at  
> [`https://pytorch.org/get-started/locally/`](https://pytorch.org/get-started/locally/)  
> to get a matching CUDA + PyTorch setup for your machine, then re-run `pip install -r requirements.txt`.

---

## 3. Download a SAM 2 checkpoint

You need at least one **SAM 2.1 checkpoint**. For example, download the *small* model:

```bash
mkdir -p checkpoints
cd checkpoints

# Example: SAM 2.1 small checkpoint
curl -O https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt

cd ..
```

You can also refer to the full list of checkpoints in the SAM 2 README:  
[`https://github.com/facebookresearch/sam2`](https://github.com/facebookresearch/sam2).

---

## 4. Running the segmentation script

The main entrypoint is `segment_ship_sam2.py`.

### Basic usage

```bash
python segment_ship_sam2.py \
  --image /absolute/path/to/your_ship_image.png \
  --checkpoint checkpoints/sam2.1_hiera_small.pt \
  --output outputs/ship_rust_cracks_overlay.png
```

- **`--image`**: path to the input image (any format OpenCV can read).
- **`--checkpoint`**: path to the downloaded `sam2.1_hiera_*.pt` checkpoint.
- **`--output`**: where to save the overlay visualization (directories auto-created).
- **`--device`** (optional):
  - Defaults to `"cuda"` if available, otherwise `"cpu"`.
  - You can force CPU with `--device cpu` (slow), or CUDA with `--device cuda`.
- **`--cfg`** (optional):
  - By default the script uses the built-in `sam2.1_hiera_small` config file that ships with the `sam2` Python package.
  - If you want a different model (e.g. large), pass the full path to another SAM 2 config YAML.

### Example: using your provided ship image

If you are running inside Cursor and have the ship image at:

```text
/Users/aina/.cursor/projects/Users-aina-Downloads-mafkin/assets/rust_2-a9bedbf3-3761-456b-908a-6ee62c9f69aa.png
```

you can call:

```bash
python segment_ship_sam2.py \
  --image /Users/aina/.cursor/projects/Users-aina-Downloads-mafkin/assets/rust_2-a9bedbf3-3761-456b-908a-6ee62c9f69aa.png \
  --checkpoint checkpoints/sam2.1_hiera_small.pt \
  --output outputs/ship_rust_cracks_overlay.png
```

After it finishes, open `outputs/ship_rust_cracks_overlay.png` to see:

- **Orange** regions: predicted *rust / corrosion*.
- **Red** regions: predicted *cracks / dark elongated damage*.

---

## 5. How it works (high level)

- The script uses **SAM 2 automatic mask generation** to propose many candidate segments over the image.
- For each mask, it computes:
  - Mean color in HSV space (from the original image).
  - Simple shape stats (bounding box and aspect ratio).
- It then applies **very simple heuristics**:
  - **Rust**:
    - Hue roughly in the orange/brown range.
    - Sufficient saturation and brightness.
  - **Cracks**:
    - Dark, relatively desaturated.
    - Bounding box with a high aspect ratio (long and thin).
- Finally, it overlays the classified regions back on the original image and writes the result to disk.

You can tweak these heuristics directly in `segment_ship_sam2.py` (function `classify_masks_rust_and_cracks`) to better match your data.

---

## 6. GitHub repo and workflow

This code is designed to live in your GitHub repo:

[`https://github.com/lubaina1904/mafikin`](https://github.com/lubaina1904/mafikin)

Typical workflow:

```bash
# Clone your repo elsewhere
git clone https://github.com/lubaina1904/mafikin.git
cd mafikin

# (Optional) create venv, then:
pip install -r requirements.txt

# Download SAM 2 checkpoint into ./checkpoints as shown above, then:
python segment_ship_sam2.py --image path/to/ship.png --checkpoint checkpoints/sam2.1_hiera_small.pt
```

You can commit any tuning you do to the heuristics or additional analysis scripts back into the same repo.

