import argparse
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch

from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
from sam2.build_sam import build_sam2
import sam2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run SAM 2 automatic segmentation on a ship image and "
            "highlight regions likely to be rust (orange/brown) and cracks (dark, elongated)."
        )
    )
    parser.add_argument(
        "--image",
        required=True,
        help="Path to the input ship image (any format readable by OpenCV).",
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help=(
            "Path to a SAM 2 checkpoint file, e.g. sam2.1_hiera_small.pt. "
            "Download from the official SAM 2 repo."
        ),
    )
    parser.add_argument(
        "--output",
        default="outputs/ship_rust_cracks_overlay.png",
        help="Path to save the overlay image with rust/cracks highlighted.",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device to use, e.g. 'cuda' or 'cpu'. Defaults to CUDA if available.",
    )
    parser.add_argument(
        "--cfg",
        default=None,
        help=(
            "Optional path to a SAM 2 config YAML. "
            "If omitted, uses the built-in sam2.1_hiera_small config from the sam2 package."
        ),
    )
    return parser.parse_args()


def resolve_default_config() -> Path:
    """
    Resolve the default SAM 2.1 small config file from the installed sam2 package.
    """
    sam2_root = Path(sam2.__file__).resolve().parent
    cfg_path = sam2_root / "configs" / "sam2.1" / "sam2.1_hiera_s.yaml"
    if not cfg_path.is_file():
        raise FileNotFoundError(
            f"Could not find default SAM 2 config at {cfg_path}. "
            "Please pass --cfg /path/to/config.yaml explicitly."
        )
    return cfg_path


def build_sam2_model(cfg_path: Path, checkpoint_path: Path, device: str) -> torch.nn.Module:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint file not found at {checkpoint_path}. "
            "Download a SAM 2.1 checkpoint from the official repository."
        )

    print(f"[INFO] Loading SAM 2 model from:\n  cfg: {cfg_path}\n  checkpoint: {checkpoint_path}\n  device: {device}")
    model = build_sam2(str(cfg_path), str(checkpoint_path), device=device)
    return model


def load_image_rgb(image_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load image with OpenCV and return (bgr, rgb) arrays.
    """
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image at {image_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return bgr, rgb


def classify_masks_rust_and_cracks(
    masks: List[dict],
    image_bgr: np.ndarray,
    min_pixels: int = 200,
) -> Tuple[List[dict], List[dict]]:
    """
    Very simple heuristic classifier on top of SAM 2 masks:
    - Rust: orange/brown, reasonably saturated regions.
    - Cracks: dark, elongated regions.

    Returns (rust_masks, crack_masks).
    """
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    rust_masks: List[dict] = []
    crack_masks: List[dict] = []

    for ann in masks:
        seg = ann.get("segmentation")
        if seg is None:
            continue

        mask = seg.astype(bool)
        pixel_count = int(mask.sum())
        if pixel_count < min_pixels:
            continue

        h_vals = hsv[..., 0][mask]
        s_vals = hsv[..., 1][mask]
        v_vals = hsv[..., 2][mask]

        mean_h = float(h_vals.mean())
        mean_s = float(s_vals.mean())
        mean_v = float(v_vals.mean())

        # Heuristic color ranges for rust (orange/brown) in OpenCV HSV (H in [0, 180])
        is_rust_color = 5.0 <= mean_h <= 30.0 and mean_s >= 60.0 and mean_v >= 40.0

        # Heuristic for cracks: dark and relatively desaturated
        bbox = ann.get("bbox", [0, 0, 0, 0])
        _, _, w, h = bbox
        aspect_ratio = max(w, h) / (min(w, h) + 1e-5) if min(w, h) > 0 else 1.0

        is_crack_like = mean_v <= 80.0 and mean_s <= 120.0 and aspect_ratio >= 3.0

        if is_rust_color:
            rust_masks.append(ann)
        elif is_crack_like:
            crack_masks.append(ann)

    return rust_masks, crack_masks


def render_overlay(
    image_bgr: np.ndarray,
    rust_masks: List[dict],
    crack_masks: List[dict],
    alpha: float = 0.6,
) -> np.ndarray:
    """
    Render an RGB overlay highlighting rust and crack regions.
    - Rust: orange.
    - Cracks: bright red.
    """
    overlay = image_bgr.copy()

    # Rust regions: orange (BGR)
    for ann in rust_masks:
        seg = ann["segmentation"].astype(bool)
        overlay[seg] = (0, 140, 255)

    # Crack regions: red (BGR)
    for ann in crack_masks:
        seg = ann["segmentation"].astype(bool)
        overlay[seg] = (0, 0, 255)

    blended = cv2.addWeighted(overlay, alpha, image_bgr, 1 - alpha, 0)
    return blended


def main() -> None:
    args = parse_args()

    image_path = Path(args.image)
    checkpoint_path = Path(args.checkpoint)
    cfg_path = Path(args.cfg) if args.cfg is not None else resolve_default_config()

    image_bgr, image_rgb = load_image_rgb(image_path)

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("[WARN] CUDA requested but not available. Falling back to CPU.")
        device = "cpu"

    model = build_sam2_model(cfg_path, checkpoint_path, device)
    mask_generator = SAM2AutomaticMaskGenerator(model)

    print("[INFO] Running SAM 2 automatic mask generation...")
    with torch.no_grad():
        anns = mask_generator.generate(image_rgb)

    print(f"[INFO] Generated {len(anns)} total masks.")
    rust_masks, crack_masks = classify_masks_rust_and_cracks(anns, image_bgr)
    print(f"[INFO] Heuristically classified {len(rust_masks)} rust regions and {len(crack_masks)} crack regions.")

    overlay = render_overlay(image_bgr, rust_masks, crack_masks)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), overlay)
    print(f"[INFO] Saved overlay visualization to {output_path}")


if __name__ == "__main__":
    main()

