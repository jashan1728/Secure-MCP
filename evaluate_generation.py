#!/usr/bin/env python3
"""
evaluate_generation.py
----------------------
Runs one full evaluation pass over the dataset after a generation of training.
For every image, records:
  - Mimicus SSIM  (attacker reconstruction quality vs original)
  - Probator risk scores for all 4 mutations
  - Auth decoder SSIM
  - Pass/fail flag for each component

Saves results to: logs/failure_list_gen{N}.json
Also prints a summary table.

Usage:
    python evaluate_generation.py \
        --clean-dir    data/coco_clean \
        --sender-ckpt  checkpoints/gen_001_sender.pth \
        --decoder-ckpt checkpoints/best_decoder.pth \
        --mimicus-ckpt checkpoints/gen_001_mimicus.pth \
        --gen          1 \
        --size         256 \
        --out-dir      logs
"""

import argparse
import json
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
from skimage.metrics import structural_similarity as ssim_fn


# ----------------------------------------------------------------
# Image utils
# ----------------------------------------------------------------

def load_image(path, size):
    img = Image.open(path).convert("RGB").resize((size, size), Image.LANCZOS)
    return transforms.ToTensor()(img).unsqueeze(0)

def to_numpy(t):
    return t.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().detach().numpy()

def ssim(a, b):
    return float(ssim_fn(to_numpy(a), to_numpy(b), data_range=1.0, channel_axis=2))


# ----------------------------------------------------------------
# Sender
# ----------------------------------------------------------------

def apply_sender(ckpt_path, img, epsilon, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    _, C, H, W = img.shape
    coeffs     = ckpt["coeffs"].to(device)
    offset_map = ckpt["offset_map"].to(device)
    if offset_map.dim() == 3:
        offset_map = offset_map.unsqueeze(0)
    if offset_map.shape[-2:] != (H, W):
        offset_map = F.interpolate(offset_map, (H, W),
                                   mode="bilinear", align_corners=False)
    x    = img.to(device)
    poly = torch.zeros_like(x)
    for k, c in enumerate(coeffs):
        poly = poly + c * (x ** (k + 1))
    delta = (poly + offset_map).clamp(-epsilon, epsilon)
    return (x + delta).clamp(0, 1)


# ----------------------------------------------------------------
# Authorised decoder
# ----------------------------------------------------------------

def _conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1),
        nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1),
        nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
    )

class StrongDecoderUNet(nn.Module):
    def __init__(self, in_ch=3, base=64):
        super().__init__()
        self.enc1       = _conv_block(in_ch,  base)
        self.enc2       = _conv_block(base,   base*2)
        self.enc3       = _conv_block(base*2, base*4)
        self.bottleneck = _conv_block(base*4, base*8)
        self.up3  = nn.ConvTranspose2d(base*8, base*4, 2, stride=2)
        self.dec3 = _conv_block(base*8, base*4)
        self.up2  = nn.ConvTranspose2d(base*4, base*2, 2, stride=2)
        self.dec2 = _conv_block(base*4, base*2)
        self.up1  = nn.ConvTranspose2d(base*2, base,   2, stride=2)
        self.dec1 = _conv_block(base*2, base)
        self.final = nn.Conv2d(base, in_ch, 1)
        self.pool  = nn.MaxPool2d(2)

    def _pad(self, x, ref):
        dh = ref.shape[2] - x.shape[2]
        dw = ref.shape[3] - x.shape[3]
        if dh or dw:
            x = F.pad(x, [0, dw, 0, dh])
        return x

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b  = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self._pad(self.up3(b),  e3), e3], dim=1))
        d2 = self.dec2(torch.cat([self._pad(self.up2(d3), e2), e2], dim=1))
        d1 = self.dec1(torch.cat([self._pad(self.up1(d2), e1), e1], dim=1))
        return torch.sigmoid(self.final(d1))

def load_decoder(ckpt_path, device):
    model = StrongDecoderUNet().to(device)
    ckpt  = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=True)
    model.eval()
    return model


# ----------------------------------------------------------------
# Mimicus
# ----------------------------------------------------------------

class LightVAEDecoder(nn.Module):
    def __init__(self, latent_dim=256):
        super().__init__()
        self.fc  = nn.Linear(latent_dim, 512 * 8 * 8)
        self.ups = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 4, 2, 1), nn.ReLU(True),
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.ReLU(True),
            nn.ConvTranspose2d(128,  64, 4, 2, 1), nn.ReLU(True),
            nn.ConvTranspose2d( 64,   3, 4, 2, 1), nn.Sigmoid(),
        )
    def forward(self, z):
        return self.ups(self.fc(z).view(-1, 512, 8, 8))

class Mimicus(nn.Module):
    def __init__(self, latent_dim=256):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(3,   64, 4, 2, 1), nn.ReLU(True),
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(True),
            nn.Conv2d(128,256, 4, 2, 1), nn.ReLU(True),
            nn.Conv2d(256,512, 4, 2, 1), nn.ReLU(True),
        )
        self.fc_mu = nn.Linear(512*8*8, latent_dim)
        self.dec   = LightVAEDecoder(latent_dim)
    def forward(self, x):
        h = self.enc(x).view(x.size(0), -1)
        return self.dec(self.fc_mu(h))

def load_mimicus(ckpt_path, device):
    model = Mimicus().to(device)
    if ckpt_path and os.path.exists(ckpt_path):
        sd = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(sd.get("model_state_dict", sd), strict=False)
    model.eval()
    return model

def run_mimicus(model, cam, device):
    with torch.no_grad():
        inp = F.interpolate(cam.to(device), (128, 128),
                            mode="bilinear", align_corners=False)
        out = F.interpolate(model(inp), cam.shape[-2:],
                            mode="bilinear", align_corners=False)
    return out.clamp(0, 1)


# ----------------------------------------------------------------
# Probator
# ----------------------------------------------------------------

def _vgg(device):
    vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT).features[:16].to(device)
    vgg.eval()
    for p in vgg.parameters():
        p.requires_grad_(False)
    return vgg

def _perc_sim(vgg, a, b):
    with torch.no_grad():
        fa, fb = vgg(a), vgg(b)
    return float(F.cosine_similarity(fa.view(1, -1), fb.view(1, -1)).item())

def _gblur(x, k=5):
    sigma = 1.5
    c = torch.arange(k, dtype=torch.float32) - k // 2
    g = torch.exp(-c**2 / (2*sigma**2)); g = g / g.sum()
    kernel = (g.unsqueeze(0) * g.unsqueeze(1)).unsqueeze(0).unsqueeze(0)
    kernel = kernel.expand(3, 1, k, k).to(x.device)
    return F.conv2d(F.pad(x, [k//2]*4, mode="reflect"), kernel, groups=3).clamp(0, 1)

def _rotate(x, angle):
    rad = torch.tensor(angle * np.pi / 180)
    c, s = torch.cos(rad).item(), torch.sin(rad).item()
    theta = torch.tensor([[c,-s,0],[s,c,0]],
                          dtype=torch.float32).unsqueeze(0).to(x.device)
    grid = F.affine_grid(theta, x.size(), align_corners=False)
    return F.grid_sample(x, grid, align_corners=False).clamp(0, 1)

MUTATIONS = {
    "noise":      lambda x: (x + 0.05 * torch.randn_like(x)).clamp(0, 1),
    "brightness": lambda x: (x * 1.3).clamp(0, 1),
    "blur":       _gblur,
    "rotation":   lambda x: _rotate(x, 15),
}

def probe(vgg, cam, orig, device):
    scores = {}
    for name, fn in MUTATIONS.items():
        m = fn(cam.to(device))
        scores[name] = round(_perc_sim(vgg, m, orig.to(device)), 4)
    return scores


# ----------------------------------------------------------------
# Main evaluation loop
# ----------------------------------------------------------------

MIMICUS_SSIM_THRESHOLD  = 0.40   # attacker breaks image if SSIM >= this
PROBATOR_RISK_THRESHOLD = 0.50   # probator risks image if ANY score >= this
DECODER_SSIM_THRESHOLD  = 0.75   # decoder fails if SSIM < this

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean-dir",    required=True)
    ap.add_argument("--sender-ckpt",  required=True)
    ap.add_argument("--decoder-ckpt", required=True)
    ap.add_argument("--mimicus-ckpt", default=None)
    ap.add_argument("--gen",          type=int, default=1)
    ap.add_argument("--size",         type=int, default=256)
    ap.add_argument("--epsilon",      type=float, default=0.3)
    ap.add_argument("--out-dir",      default="logs")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device: %s" % device)
    os.makedirs(args.out_dir, exist_ok=True)

    exts   = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"}
    images = sorted([
        os.path.join(args.clean_dir, f)
        for f in os.listdir(args.clean_dir)
        if os.path.splitext(f)[1].lower() in exts
    ])
    print("Found %d images" % len(images))

    decoder = load_decoder(args.decoder_ckpt, device)
    mimicus = load_mimicus(args.mimicus_ckpt, device)
    vgg     = _vgg(device)

    results     = []
    mim_breaks  = 0
    prob_risks  = 0
    dec_fails   = 0
    mim_ssims   = []
    dec_ssims   = []
    prob_avgs   = []

    for i, img_path in enumerate(images):
        stem = os.path.splitext(os.path.basename(img_path))[0]
        if (i + 1) % 10 == 0 or i == 0:
            print("  [%d/%d] %s" % (i+1, len(images), stem))

        orig = load_image(img_path, args.size)
        cam  = apply_sender(args.sender_ckpt, orig, args.epsilon, device)

        # auth decoder
        with torch.no_grad():
            decoded = decoder(cam.to(device)).cpu()
        dec_s = ssim(orig, decoded)

        # mimicus
        mim_out = run_mimicus(mimicus, cam, device).cpu()
        mim_s   = ssim(orig, mim_out)

        # probator
        prob_scores = probe(vgg, cam, orig, device)
        prob_max    = max(prob_scores.values())
        prob_avg    = round(sum(prob_scores.values()) / len(prob_scores), 4)

        # pass / fail flags
        mim_broke  = mim_s  >= MIMICUS_SSIM_THRESHOLD
        prob_risky = prob_max >= PROBATOR_RISK_THRESHOLD
        dec_failed = dec_s  <  DECODER_SSIM_THRESHOLD

        if mim_broke:  mim_breaks += 1
        if prob_risky: prob_risks  += 1
        if dec_failed: dec_fails   += 1

        mim_ssims.append(mim_s)
        dec_ssims.append(dec_s)
        prob_avgs.append(prob_avg)

        results.append({
            "image":        stem,
            "dec_ssim":     round(dec_s,   4),
            "mim_ssim":     round(mim_s,   4),
            "prob_scores":  prob_scores,
            "prob_avg":     prob_avg,
            "mim_broke":    mim_broke,
            "prob_risky":   prob_risky,
            "dec_failed":   dec_failed,
        })

    n = len(images)
    summary = {
        "generation":          args.gen,
        "total_images":        n,
        "mim_break_rate":      round(mim_breaks  / n, 4),
        "prob_risk_rate":      round(prob_risks   / n, 4),
        "dec_fail_rate":       round(dec_fails    / n, 4),
        "mean_mim_ssim":       round(float(np.mean(mim_ssims)), 4),
        "mean_dec_ssim":       round(float(np.mean(dec_ssims)), 4),
        "mean_prob_avg":       round(float(np.mean(prob_avgs)), 4),
        "mim_break_count":     mim_breaks,
        "prob_risk_count":     prob_risks,
        "dec_fail_count":      dec_fails,
    }

    output = {"summary": summary, "per_image": results}
    out_path = os.path.join(args.out_dir, "failure_list_gen%03d.json" % args.gen)
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)

    print("\n" + "="*55)
    print("  Generation %d  Evaluation Summary" % args.gen)
    print("="*55)
    print("  Images evaluated  : %d" % n)
    print("  Mimicus break rate: %.1f%%  (%d/%d broken)" % (
        summary["mim_break_rate"]*100, mim_breaks, n))
    print("  Probator risk rate: %.1f%%  (%d/%d at risk)" % (
        summary["prob_risk_rate"]*100, prob_risks, n))
    print("  Decoder fail rate : %.1f%%  (%d/%d failed)" % (
        summary["dec_fail_rate"]*100, dec_fails, n))
    print("  Mean Mimicus SSIM : %.4f" % summary["mean_mim_ssim"])
    print("  Mean Decoder SSIM : %.4f" % summary["mean_dec_ssim"])
    print("  Mean Probator avg : %.4f" % summary["mean_prob_avg"])
    print("="*55)
    print("  Saved -> %s" % out_path)


if __name__ == "__main__":
    main()
