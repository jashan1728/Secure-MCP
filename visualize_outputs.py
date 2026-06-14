#!/usr/bin/env python3
"""
visualize_outputs.py
--------------------
Generates a 5-panel visual strip for each image:
  [Clean] [Encoded] [Adversarial] [Reconstruction] [Delta x10]

FIXED:
  - adv = encoded + 0.1 * tanh_out  (constrained perturbation, not raw tanh)
  - delta is amplified x10 for visibility
  - All panels are properly clamped to [0,1]
  - Metrics displayed: Mimicus score, ProbRisk (VGG cosine), SSIM, DecL1
"""

import os
import sys
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torchvision import transforms
import torchvision.models as tv_models
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from adversarial.train_robust import SenderNet, MimicusNet, VAEDecoder

# ── Config ────────────────────────────────────────────────────────────────────
CLEAN_DIR   = "data/coco_clean"
ENCODED_DIR = "data/coco_encoded"
SENDER_CKPT = "checkpoints/gen004sender.pth"   # change to your best gen
DECODER_CKPT= "checkpoints/best_decoder.pth"
OUT_DIR     = "presentation_outputs"
N_IMAGES    = 6
IMG_SIZE    = 256

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# ── Load models ───────────────────────────────────────────────────────────────
sender  = SenderNet().to(device)
decoder = VAEDecoder().to(device)

sender.load_state_dict(torch.load(SENDER_CKPT,  map_location=device))
decoder_ckpt = torch.load(DECODER_CKPT, map_location=device)
decoder.load_state_dict(decoder_ckpt)

sender.eval()
decoder.eval()

# VGG for perceptual risk
vgg = tv_models.vgg16(weights=tv_models.VGG16_Weights.IMAGENET1K_V1)
vgg_feat = nn.Sequential(*list(vgg.features.children())[:16]).to(device)
for p in vgg_feat.parameters():
    p.requires_grad_(False)
vgg_feat.eval()

print(f"Sender loaded: {SENDER_CKPT}")
print(f"Decoder loaded: {DECODER_CKPT}")

# ── Helpers ───────────────────────────────────────────────────────────────────
tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
])

def to_np(t):
    return t.detach().cpu().squeeze(0).permute(1, 2, 0).numpy().clip(0, 1)

def ssim(x, y, k=11):
    C1, C2 = 0.01**2, 0.03**2
    pad = k // 2
    mx = F.avg_pool2d(x, k, 1, pad)
    my = F.avg_pool2d(y, k, 1, pad)
    sx = F.avg_pool2d(x*x, k, 1, pad) - mx**2
    sy = F.avg_pool2d(y*y, k, 1, pad) - my**2
    sxy= F.avg_pool2d(x*y, k, 1, pad) - mx*my
    num = (2*mx*my + C1)*(2*sxy + C2)
    den = (mx**2 + my**2 + C1)*(sx + sy + C2)
    return float((num/den).mean())

def perceptual_risk(adv, clean):
    with torch.no_grad():
        fa = vgg_feat(adv).flatten(1)
        fc = vgg_feat(clean).flatten(1)
    return float(F.cosine_similarity(fa, fc).mean())

def classify_difficulty(risk, ssim_val, dec_l1):
    if risk > 0.70 or dec_l1 > 0.10:
        return "HARD", "#c0392b"
    elif risk > 0.50:
        return "MEDIUM", "#e67e22"
    return "EASY", "#27ae60"

# ── Process images ────────────────────────────────────────────────────────────
os.makedirs(OUT_DIR, exist_ok=True)
image_files = sorted(os.listdir(CLEAN_DIR))[:N_IMAGES]

for fname in image_files:
    clean_path   = os.path.join(CLEAN_DIR,   fname)
    encoded_path = os.path.join(ENCODED_DIR, fname)

    if not os.path.isfile(encoded_path):
        print(f"  Skipping {fname} — no encoded pair found")
        continue

    clean   = tf(Image.open(clean_path).convert("RGB")).unsqueeze(0).to(device)
    encoded = tf(Image.open(encoded_path).convert("RGB")).unsqueeze(0).to(device)

    with torch.no_grad():
        # CORRECT adversarial image computation
        # SenderNet.forward() now returns (encoded + 0.1*tanh_out).clamp(0,1)
        adv = sender(encoded)                           # [0, 1]  ← FIXED
        delta_vis = (adv - encoded).abs().clamp(0,1) * 10  # amplify ×10
        recon = decoder(adv)                            # [0, 1]  ← sigmoid FIXED

    # Metrics
    ssim_val  = ssim(adv, clean)
    dec_l1    = float(F.l1_loss(recon, clean))
    prob_risk = perceptual_risk(adv, clean)
    mim_score = float(F.cosine_similarity(
        vgg_feat(adv).flatten(1), vgg_feat(clean).flatten(1)
    ))
    difficulty, diff_color = classify_difficulty(prob_risk, ssim_val, dec_l1)

    # ── Plot 5-panel strip ────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    fig.patch.set_facecolor("#111111")

    panels = [
        (clean,     "Clean",          "#ffffff"),
        (encoded,   "Encoded",        "#aaaaaa"),
        (adv,       "Adversarial",    "#f39c12"),
        (recon,     "Reconstruction", "#27ae60"),
        (delta_vis, "Delta ×10",      "#e74c3c"),
    ]

    for ax, (img, title, col) in zip(axes, panels):
        ax.imshow(to_np(img))
        ax.set_title(title, color=col, fontsize=11, fontweight="bold", pad=4)
        ax.axis("off")
        for sp in ax.spines.values():
            sp.set_edgecolor(col)
            sp.set_linewidth(1.5)
            sp.set_visible(True)

    stem = os.path.splitext(fname)[0]
    subtitle = (
        f"Mimicus={mim_score:.3f}  ProbRisk={prob_risk:.3f}  "
        f"SSIM={ssim_val:.3f}  DecL1={dec_l1:.4f}  "
        f"[{difficulty}]  {stem}"
    )
    fig.text(0.5, 0.01, subtitle, ha="center", fontsize=9,
             color=diff_color, fontweight="bold")

    plt.tight_layout(rect=[0, 0.06, 1, 1])
    out_path = os.path.join(OUT_DIR, f"{stem}_strip.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved: {out_path}  [{difficulty}]  risk={prob_risk:.3f}  ssim={ssim_val:.3f}  dec_l1={dec_l1:.4f}")

print(f"\nDone. All strips saved to {OUT_DIR}/")