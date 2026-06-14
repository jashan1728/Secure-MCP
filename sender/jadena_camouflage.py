"""
sender/jadena_camouflage.py
---------------------------
Main camouflage generation using Jadena noise burnishing technique.

Changes from the original (new MSCOCO structure)
-------------------------------------------------
1. load_sender() added — automatically loads checkpoints/robust_sender.pth
   produced by adversarial/train_robust.py when it exists.
2. Default checkpoint is 'checkpoints/robust_sender.pth' (new layout).
3. save_image → save_tensor_as_image (matches new utils.py).
4. --sender-ckpt and --no-robust CLI flags added.

Usage
-----
# Normal use (auto-loads robust weights if available)
python sender/jadena_camouflage.py --input image.jpg --output out/final/cam.png

# Explicit checkpoint
python sender/jadena_camouflage.py --input image.jpg --output out/final/cam.png \
    --sender-ckpt checkpoints/robust_sender.pth

# Force bare model (dev/debug only)
python sender/jadena_camouflage.py --input image.jpg --output out/final/cam.png \
    --no-robust
"""

import argparse
import logging
import os
import sys

import torch
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sender.exposure import PolynomialExposure, compute_camouflage_loss
from sender.utils import load_image, save_tensor_as_image

logger = logging.getLogger(__name__)

# Default robust checkpoint path (new layout)
DEFAULT_ROBUST_CKPT = "checkpoints/robust_sender.pth"


# ---------------------------------------------------------------------------
def load_sender(
    ckpt_path: str = None,
    no_robust: bool = False,
    degree: int = 2,
    image_size: int = 256,
    device: str = "cpu",
) -> PolynomialExposure:
    """
    Create a PolynomialExposure sender with automatic checkpoint loading.

    Priority
    --------
    1. Explicit ckpt_path (if given and file exists)
    2. DEFAULT_ROBUST_CKPT = 'checkpoints/robust_sender.pth'
    3. Bare random-init model (warning printed)

    Parameters
    ----------
    ckpt_path   : path from --sender-ckpt CLI flag (may be None)
    no_robust   : if True, skip all loading (bare model)
    degree      : polynomial degree for PolynomialExposure
    image_size  : H=W used for offset_map initialisation
    device      : torch device string
    """
    model = PolynomialExposure(degree=degree, H=image_size, W=image_size)

    if no_robust:
        logger.warning(
            "[Sender] --no-robust set. Using bare weights. "
            "NOT recommended for production."
        )
        return model.to(device)

    candidates = []
    if ckpt_path:
        candidates.append(ckpt_path)
    candidates.append(DEFAULT_ROBUST_CKPT)

    for path in candidates:
        if os.path.isfile(path):
            model.load_state_dict(torch.load(path, map_location=device))
            logger.info(
                "[Sender] ✓ Loaded ROBUST weights from '%s'. "
                "Sender is hardened against Mimicus/Probator attacks.", path
            )
            return model.to(device)

    logger.warning(
        "[Sender] ⚠ No robust checkpoint found (tried: %s). "
        "Using bare weights — run adversarial/train_robust.py first.",
        ", ".join(f"'{c}'" for c in candidates),
    )
    return model.to(device)


# ---------------------------------------------------------------------------
def generate_camouflaged_image(
    model,
    img,
    num_steps=50,
    epsilon=0.2,
    step_size=0.02,
    degree=2,
    save_intermediates=False,
    save_every=10,
    return_intermediates=False,
    intermediate_dir=None,
    base_name="camouflaged",
):
    """
    Generate camouflaged image using Jadena optimisation.

    Parameters
    ----------
    model      : ResNet-50 feature extractor (as in build_pairs.py)
    img        : Tensor (1, 3, H, W) in [0, 1]
    num_steps  : optimisation steps
    epsilon    : L-inf noise budget
    step_size  : Adam learning rate
    degree     : polynomial degree for PolynomialExposure
    save_intermediates, save_every, return_intermediates, intermediate_dir,
    base_name  : intermediate frame options (unchanged from original)

    Returns
    -------
    final_img    : Tensor (1, 3, H, W) — camouflaged image
    intermediates: list[Tensor] — only if return_intermediates=True
    """
    device = img.device
    B, C, H, W = img.shape

    # Fresh PolynomialExposure per image (per-image optimisation loop)
    exposure = PolynomialExposure(degree=degree, H=H, W=W).to(device)
    noise    = torch.zeros_like(img, requires_grad=True)

    params    = list(exposure.parameters()) + [noise]
    optimizer = torch.optim.Adam(params, lr=step_size)

    intermediates = []
    print(f"Starting camouflage optimisation for {num_steps} steps...")

    for t in range(num_steps):
        optimizer.zero_grad()

        I_cam = exposure(img) + noise
        I_cam = torch.clamp(I_cam, 0.0, 1.0)

        loss = compute_camouflage_loss(model, img, I_cam, exposure, noise, epsilon)
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            noise.clamp_(-epsilon, epsilon)

        if (t + 1) % 10 == 0:
            print(f"  Step {t+1}/{num_steps}, Loss: {loss.item():.4f}")

        if save_intermediates and ((t + 1) % save_every == 0 or t == num_steps - 1):
            snap = I_cam.detach().cpu().clone()
            if return_intermediates:
                intermediates.append(snap)
            if intermediate_dir is not None:
                os.makedirs(intermediate_dir, exist_ok=True)
                out_path = os.path.join(
                    intermediate_dir, f"{base_name}_step{t+1:03d}.png"
                )
                save_tensor_as_image(snap, out_path)
                print(f"    Saved intermediate: {out_path}")

    final_img = I_cam.detach()
    if return_intermediates:
        return final_img, intermediates
    return final_img


# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Jadena camouflage with optional robust sender weights"
    )
    parser.add_argument("--input",    required=True)
    parser.add_argument("--output",   required=True)
    parser.add_argument("--sender-ckpt", default=None,
                        help="Explicit robust sender checkpoint path. "
                             f"Defaults to '{DEFAULT_ROBUST_CKPT}'.")
    parser.add_argument("--no-robust", action="store_true",
                        help="Skip checkpoint loading (bare model)")
    parser.add_argument("--steps",    type=int,   default=80)
    parser.add_argument("--epsilon",  type=float, default=0.3)
    parser.add_argument("--step-size",type=float, default=0.02)
    parser.add_argument("--degree",   type=int,   default=2)
    parser.add_argument("--save-intermediates", action="store_true")
    parser.add_argument("--save-every",         type=int, default=10)
    parser.add_argument("--intermediate-dir",   default=None)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    # Load ResNet feature extractor
    logger.info("Loading ResNet-50 feature extractor...")
    resnet = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1).to(device).eval()

    # Check for robust sender — log which weights are in use
    load_sender(
        ckpt_path=args.sender_ckpt,
        no_robust=args.no_robust,
        degree=args.degree,
        device=str(device),
    )

    img = load_image(args.input).to(device)
    logger.info("Input: %s  shape=%s", args.input, tuple(img.shape))

    base_name = os.path.splitext(os.path.basename(args.output))[0]
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    I_cam = generate_camouflaged_image(
        model=resnet,
        img=img,
        num_steps=args.steps,
        epsilon=args.epsilon,
        step_size=args.step_size,
        degree=args.degree,
        save_intermediates=args.save_intermediates,
        save_every=args.save_every,
        return_intermediates=False,
        intermediate_dir=args.intermediate_dir,
        base_name=base_name,
    )

    save_tensor_as_image(I_cam.cpu(), args.output)
    logger.info("✓ Saved camouflaged image → %s", args.output)


if __name__ == "__main__":
    main()
