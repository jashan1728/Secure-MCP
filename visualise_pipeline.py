#!/usr/bin/env python3
"""
visualise_pipeline.py
Generates a 3-row visual summary of the full camouflage pipeline.

Usage:
    python visualise_pipeline.py \
        --image        data/coco_clean/img_001309.png \
        --sender-ckpt  checkpoints/robust_sender_v2.pth \
        --decoder-ckpt checkpoints/best_decoder.pth \
        --out          results/pipeline_demo.png \
        --size         256 \
        --n-images     5
"""

import argparse
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from skimage.metrics import structural_similarity as ssim_fn


# ------------------------------------------------------------
#  1. IMAGE I/O
# ------------------------------------------------------------

def load_image(path, size):
    img = Image.open(path).convert("RGB").resize((size, size), Image.LANCZOS)
    return transforms.ToTensor()(img).unsqueeze(0)

def to_numpy(t):
    return t.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().detach().numpy()

def ssim(a, b):
    return ssim_fn(to_numpy(a), to_numpy(b), data_range=1.0, channel_axis=2)

def psnr(a, b):
    mse = F.mse_loss(a.cpu(), b.cpu()).item()
    return 100.0 if mse == 0 else 10 * np.log10(1.0 / mse)


# ------------------------------------------------------------
#  2. SENDER  (coeffs + offset_map checkpoint)
# ------------------------------------------------------------

def load_sender_and_apply(ckpt_path, img, epsilon, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    _, C, H, W = img.shape
    coeffs     = ckpt["coeffs"].to(device)
    offset_map = ckpt["offset_map"].to(device)
    if offset_map.dim() == 3:
        offset_map = offset_map.unsqueeze(0)
    if offset_map.shape[-2:] != (H, W):
        offset_map = F.interpolate(offset_map, (H, W), mode="bilinear", align_corners=False)
    x    = img.to(device)
    poly = torch.zeros_like(x)
    for k, c in enumerate(coeffs):
        poly = poly + c * (x ** (k + 1))
    delta      = (poly + offset_map).clamp(-epsilon, epsilon)
    camouflage = (x + delta).clamp(0, 1)
    print("  [sender] coeffs=%s  delta.norm=%.4f" % (
        coeffs.detach().cpu().numpy().round(4), delta.norm().item()))
    return camouflage, delta


# ------------------------------------------------------------
#  3. AUTHORISED DECODER  (StrongDecoderUNet)
# ------------------------------------------------------------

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
        self.enc1       = _conv_block(in_ch,   base)
        self.enc2       = _conv_block(base,    base*2)
        self.enc3       = _conv_block(base*2,  base*4)
        self.bottleneck = _conv_block(base*4,  base*8)
        self.up3        = nn.ConvTranspose2d(base*8, base*4, 2, stride=2)
        self.dec3       = _conv_block(base*8,  base*4)
        self.up2        = nn.ConvTranspose2d(base*4, base*2, 2, stride=2)
        self.dec2       = _conv_block(base*4,  base*2)
        self.up1        = nn.ConvTranspose2d(base*2, base,   2, stride=2)
        self.dec1       = _conv_block(base*2,  base)
        self.final      = nn.Conv2d(base, in_ch, 1)
        self.pool       = nn.MaxPool2d(2)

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


# ------------------------------------------------------------
#  4. MIMICUS  (attacker VAE)
# ------------------------------------------------------------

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

def mimicus_attempt(cam, device, ckpt_path=None):
    model = Mimicus().to(device)
    if ckpt_path and os.path.exists(ckpt_path):
        sd = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(sd.get("model_state_dict", sd), strict=False)
    model.eval()
    with torch.no_grad():
        inp = F.interpolate(cam.to(device), (128, 128), mode="bilinear", align_corners=False)
        out = F.interpolate(model(inp), cam.shape[-2:], mode="bilinear", align_corners=False)
    return out.clamp(0, 1)


# ------------------------------------------------------------
#  5. PROBATOR  (mutation risk scorer)
# ------------------------------------------------------------

def _vgg(device):
    vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT).features[:16].to(device)
    vgg.eval()
    for p in vgg.parameters():
        p.requires_grad_(False)
    return vgg

def _perc_sim(vgg, a, b):
    with torch.no_grad():
        fa, fb = vgg(a), vgg(b)
    return F.cosine_similarity(fa.view(1, -1), fb.view(1, -1)).item()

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
    theta = torch.tensor([[c,-s,0],[s,c,0]], dtype=torch.float32).unsqueeze(0).to(x.device)
    grid  = F.affine_grid(theta, x.size(), align_corners=False)
    return F.grid_sample(x, grid, align_corners=False).clamp(0, 1)

MUTATIONS = {
    "noise":      lambda x: (x + 0.05 * torch.randn_like(x)).clamp(0, 1),
    "brightness": lambda x: (x * 1.3).clamp(0, 1),
    "blur":       _gblur,
    "rotation":   lambda x: _rotate(x, 15),
}

def probator_probe(cam, orig, device):
    vgg = _vgg(device)
    cam_d, orig_d = cam.to(device), orig.to(device)
    scores, mutated = {}, {}
    for name, fn in MUTATIONS.items():
        m = fn(cam_d)
        scores[name]  = round(_perc_sim(vgg, m, orig_d), 4)
        mutated[name] = m
    return scores, mutated


# ------------------------------------------------------------
#  6. PLOTTING
# ------------------------------------------------------------

ACCENT    = "#01696f"
BAD_COL   = "#a12c7b"
THRESHOLD = 0.50
TFS       = 9
LFS       = 7

def _show(ax, t, title, sub=None):
    ax.imshow(to_numpy(t))
    ax.set_title(title, fontsize=TFS, fontweight="bold", pad=3)
    if sub:
        ax.text(0.5, -0.07, sub, transform=ax.transAxes,
                ha="center", fontsize=LFS, color="#555")
    ax.axis("off")

def _border(ax, color):
    for sp in ax.spines.values():
        sp.set_edgecolor(color); sp.set_linewidth(1.8); sp.set_visible(True)

def plot_all(orig, cam, delta, decoded, mim_out,
             prob_scores, prob_mutated, out_path):

    fig = plt.figure(figsize=(18, 13))
    fig.patch.set_facecolor("#f7f6f2")
    gs  = GridSpec(3, 6, figure=fig,
                   hspace=0.48, wspace=0.25,
                   top=0.93, bottom=0.04, left=0.03, right=0.97)

    fig.text(0.5, 0.965, "Camouflage Pipeline - Visual Evaluation",
             ha="center", fontsize=14, fontweight="bold", color="#1a1a1a")

    # ---- Row 1 : pipeline stages ------------------------------------
    s_cam = ssim(orig, cam)
    s_dec = ssim(orig, decoded)
    s_mim = ssim(orig, mim_out)
    p_dec = psnr(orig, decoded)
    p_mim = psnr(orig, mim_out)

    panels = [
        (0, orig,    "1. Original",             "",                              "#555"),
        (1, cam,     "2. Camouflaged (Sender)",  "SSIM vs orig: %.3f" % s_cam,   "#555"),
        (2, None,    "3. Pixel diff x5",         "noise pattern",                "#555"),
        (3, decoded, "4. Auth Decoded",          "SSIM=%.3f  PSNR=%.1fdB" % (s_dec, p_dec), ACCENT),
        (4, mim_out, "5. Mimicus (Attacker)",    "SSIM=%.3f  PSNR=%.1fdB" % (s_mim, p_mim), BAD_COL),
    ]

    for col, img, title, sub, border in panels:
        ax = fig.add_subplot(gs[0, col])
        if img is None:
            diff = ((cam.cpu() - orig.cpu()).abs() * 5).clamp(0, 1)
            _show(ax, diff, title, sub)
        else:
            _show(ax, img, title, sub)
        _border(ax, border)

    # legend panel
    ax_leg = fig.add_subplot(gs[0, 5])
    ax_leg.axis("off")
    ax_leg.text(0.5, 0.95, "Legend", ha="center", fontsize=8,
                fontweight="bold", transform=ax_leg.transAxes)
    for i, (c, lbl) in enumerate([
        (ACCENT,  "Green = authorised"),
        (BAD_COL, "Pink  = attacker"),
        ("#555",  "Gray  = intermediate"),
    ]):
        ax_leg.text(0.05, 0.75 - i*0.20, lbl, transform=ax_leg.transAxes,
                    fontsize=7, color=c)

    # ---- Row 2 : Probator mutations ---------------------------------
    for col, name in enumerate(list(prob_mutated.keys())):
        ax  = fig.add_subplot(gs[1, col])
        risk = prob_scores[name]
        _show(ax, prob_mutated[name],
              "Mutation: %s" % name,
              "Risk: %.3f" % risk)
        _border(ax, BAD_COL if risk > THRESHOLD else ACCENT)

    ax_bar = fig.add_subplot(gs[1, 4:6])
    names  = list(prob_scores.keys())
    vals   = list(prob_scores.values())
    colors = [BAD_COL if v > THRESHOLD else ACCENT for v in vals]
    bars   = ax_bar.barh(names, vals, color=colors, height=0.5)
    ax_bar.axvline(THRESHOLD, color="#aaa", ls="--", lw=1.2,
                   label="Threshold %.2f" % THRESHOLD)
    ax_bar.set_xlim(0, 1.0)
    ax_bar.set_xlabel("Perceptual similarity to original", fontsize=7)
    ax_bar.set_title("Probator Risk Scores (lower = camouflage held)",
                     fontsize=TFS, fontweight="bold")
    ax_bar.legend(fontsize=6)
    ax_bar.tick_params(axis="both", labelsize=7)
    ax_bar.set_facecolor("#f9f8f5")
    for bar, val in zip(bars, vals):
        ax_bar.text(val + 0.01, bar.get_y() + bar.get_height()/2,
                    "%.3f" % val, va="center", fontsize=7)

    # ---- Row 3 : summary table --------------------------------------
    ax_tbl = fig.add_subplot(gs[2, :])
    ax_tbl.axis("off")

    dec_lbl = "[PASS]" if s_dec >= 0.85 else "[MARGINAL]" if s_dec >= 0.65 else "[FAIL]"
    mim_lbl = "[GOOD - attacker failed]" if s_mim < 0.40 else "[PARTIAL]" if s_mim < 0.65 else "[BAD - attacker succeeded]"
    prob_ok = all(v < THRESHOLD for v in prob_scores.values())
    prob_lbl = "All below threshold" if prob_ok else "Some above threshold"

    rows = [
        ["Jadena Sender",  "Camouflages image",
         "SSIM vs orig = %.3f" % s_cam,         "Lower = more distorted"],
        ["Auth Decoder",   "Recovers original",
         "SSIM=%.3f %s" % (s_dec, dec_lbl),     "Target >= 0.85"],
        ["Mimicus",        "Attacker reconstruction",
         "SSIM=%.3f %s" % (s_mim, mim_lbl),     "Target < 0.40"],
        ["Probator",       "Mutation leak risk",
         prob_lbl,                               "All scores < 0.50 is ideal"],
        ["Praeceptor",     "Robust training controller",
         "alpha=1.2  beta=0.5  gamma=2.0",       "Balances all three losses"],
    ]
    cols = ["Component", "Role", "Result", "Criterion"]
    tbl  = ax_tbl.table(cellText=rows, colLabels=cols,
                        loc="center", cellLoc="left")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1, 1.7)
    for j in range(len(cols)):
        tbl[0, j].set_facecolor(ACCENT)
        tbl[0, j].set_text_props(color="white", fontweight="bold")
    for i in range(1, len(rows)+1):
        bg = "#f3f0ec" if i % 2 == 0 else "#ffffff"
        for j in range(len(cols)):
            tbl[i, j].set_facecolor(bg)

    ax_tbl.set_title("Component Summary", fontsize=TFS, fontweight="bold", pad=6)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print("  [OK] Saved -> %s" % out_path)


# ------------------------------------------------------------
#  7. MAIN
# ------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image",        required=True)
    ap.add_argument("--sender-ckpt",  required=True)
    ap.add_argument("--decoder-ckpt", required=True)
    ap.add_argument("--mimicus-ckpt", default=None)
    ap.add_argument("--out",          default="results/pipeline_demo.png")
    ap.add_argument("--size",         type=int,   default=256)
    ap.add_argument("--epsilon",      type=float, default=0.3)
    ap.add_argument("--n-images",     type=int,   default=1,
                    help="Process first N images from the folder of --image")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device: %s" % device)

    # collect image paths
    img_dir  = os.path.dirname(os.path.abspath(args.image))
    exts     = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"}
    all_imgs = sorted([
        os.path.join(img_dir, f) for f in os.listdir(img_dir)
        if os.path.splitext(f)[1].lower() in exts
    ])
    # put explicitly named image first
    abs_ref = os.path.abspath(args.image)
    all_imgs = [args.image] + [p for p in all_imgs if os.path.abspath(p) != abs_ref]
    images = all_imgs[:args.n_images]
    print("Processing %d image(s): %s" % (
        len(images), [os.path.basename(p) for p in images]))

    # load decoder once
    print("Loading authorised decoder ...")
    decoder = load_decoder(args.decoder_ckpt, device)

    out_base, out_ext = os.path.splitext(args.out)
    out_ext = out_ext or ".png"

    for idx, img_path in enumerate(images):
        stem = os.path.splitext(os.path.basename(img_path))[0]
        out_path = args.out if len(images) == 1 else \
                   "%s_%03d_%s%s" % (out_base, idx+1, stem, out_ext)
        print("\n[%d/%d] %s" % (idx+1, len(images), stem))

        orig = load_image(img_path, args.size)

        print("  Running sender ...")
        cam, delta = load_sender_and_apply(
            args.sender_ckpt, orig, args.epsilon, device)

        print("  Running authorised decoder ...")
        with torch.no_grad():
            decoded = decoder(cam.to(device)).cpu()

        print("  Running Mimicus ...")
        mim_out = mimicus_attempt(cam, device, args.mimicus_ckpt).cpu()

        print("  Running Probator ...")
        prob_scores, prob_mutated = probator_probe(cam, orig, device)
        print("  Probator scores: %s" % prob_scores)

        print("  Rendering figure ...")
        plot_all(orig.cpu(), cam.cpu(), delta.cpu(),
                 decoded, mim_out,
                 prob_scores, prob_mutated,
                 out_path=out_path)

    print("\nAll done. %d result(s) saved." % len(images))


if __name__ == "__main__":
    main()
