"""
scripts/evaluate_all.py
Visual evaluation of the full pipeline for professor demo.

Generates THREE output figures:
  out/eval/1_pipeline_comparison.png
  out/eval/2_probator_mutations.png
  out/eval/3_metrics_summary.png

Usage
-----
python scripts/evaluate_all.py --use-prebuilt --n-samples 4
python scripts/evaluate_all.py --image data/coco_clean/000000001.jpg --use-prebuilt
"""

import argparse, os, sys, random, math
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torchvision.models import vgg16, VGG16_Weights

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from sender.utils import load_image
from sender.jadena_camouflage import generate_camouflaged_image
from receiver.decoder_model import StrongDecoderUNet
from adversarial.mimicus import Mimicus
from adversarial.probator import Probator


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def tensor_to_numpy(t):
    t = t.detach().cpu().squeeze(0)
    arr = t.permute(1, 2, 0).numpy()
    return np.clip(arr, 0.0, 1.0)


def psnr(a, b):
    mse = F.mse_loss(a, b).item()
    return float("inf") if mse == 0 else 10.0 * math.log10(1.0 / mse)


def ssim_approx(a, b):
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    mu1 = F.avg_pool2d(a, 11, 1, 5)
    mu2 = F.avg_pool2d(b, 11, 1, 5)
    mu1_sq, mu2_sq = mu1 ** 2, mu2 ** 2
    s1  = F.avg_pool2d(a * a, 11, 1, 5) - mu1_sq
    s2  = F.avg_pool2d(b * b, 11, 1, 5) - mu2_sq
    s12 = F.avg_pool2d(a * b, 11, 1, 5) - mu1 * mu2
    num = (2 * mu1 * mu2 + C1) * (2 * s12 + C2)
    den = (mu1_sq + mu2_sq + C1) * (s1 + s2 + C2)
    return (num / den).mean().item()


def l1_score(a, b):
    return F.l1_loss(a, b).item()


def gaussian_blur(x, kernel_size=9, sigma=1.5):
    k = kernel_size
    ax = torch.arange(k, dtype=torch.float32, device=x.device) - k // 2
    gauss = torch.exp(-ax ** 2 / (2 * sigma ** 2))
    gauss = gauss / gauss.sum()
    kernel = (gauss[:, None] * gauss[None, :]).expand(3, 1, k, k)
    return F.conv2d(x, kernel, padding=k // 2, groups=3)


def rotate_img(x, degrees):
    cos_t = math.cos(math.radians(degrees))
    sin_t = math.sin(math.radians(degrees))
    theta = torch.tensor([[cos_t, -sin_t, 0],
                           [sin_t,  cos_t, 0]],
                          dtype=torch.float32, device=x.device).unsqueeze(0)
    grid = F.affine_grid(theta, x.size(), align_corners=False)
    return F.grid_sample(x, grid, align_corners=False)


# ---------------------------------------------------------------------------
# Figure 1 – Pipeline comparison
# ---------------------------------------------------------------------------

def plot_pipeline(originals, camouflaged_list, decoded_list, mimicus_list,
                  metrics_list, save_path):
    n = len(originals)
    fig, axes = plt.subplots(n, 4, figsize=(18, 4.5 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    col_titles = [
        "Original",
        "Camouflaged (unreadable to humans)",
        "Authorised Decode (LLM receiver)",
        "Mimicus Attempt (attacker - should fail)",
    ]
    for j, ct in enumerate(col_titles):
        axes[0, j].set_title(ct, fontsize=11, fontweight="bold", pad=8)

    bg_colors = ["white", "#fff3cd", "#d4edda", "#f8d7da"]

    for i in range(n):
        m = metrics_list[i]
        imgs   = [originals[i], camouflaged_list[i], decoded_list[i], mimicus_list[i]]
        labels = [
            "",
            "PSNR vs orig: %.1f dB  SSIM: %.3f" % (m["cam_psnr"], m["cam_ssim"]),
            "PSNR vs orig: %.1f dB  SSIM: %.3f  L1: %.4f" % (m["dec_psnr"], m["dec_ssim"], m["dec_l1"]),
            "PSNR vs orig: %.1f dB  SSIM: %.3f  L1: %.4f" % (m["mim_psnr"], m["mim_ssim"], m["mim_l1"]),
        ]
        for j, (img, label, bg) in enumerate(zip(imgs, labels, bg_colors)):
            ax = axes[i, j]
            ax.imshow(tensor_to_numpy(img))
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("gray"); sp.set_linewidth(1.2)
            ax.set_facecolor(bg)
            if label:
                ax.set_xlabel(label, fontsize=9, color="#333333")

    fig.suptitle("Full Jadena Pipeline - Component-wise Visual Evaluation",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: %s" % save_path)


# ---------------------------------------------------------------------------
# Figure 2 – Probator mutations
# ---------------------------------------------------------------------------

def plot_probator_mutations(original, camouflaged, device, save_path):
    vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features[:16].to(device).eval()

    def vgg_sim(a, b):
        with torch.no_grad():
            fa = vgg(a).flatten(1)
            fb = vgg(b).flatten(1)
        return F.cosine_similarity(fa, fb).item()

    orig_d = original.to(device)
    cam_d  = camouflaged.to(device)

    mutations = [
        ("Gaussian Noise",  lambda x: torch.clamp(x + 0.05 * torch.randn_like(x), 0, 1)),
        ("Brightness +30%", lambda x: torch.clamp(x * 1.3, 0, 1)),
        ("Blur sigma=1.5",  lambda x: gaussian_blur(x)),
        ("Rotation 15 deg", lambda x: rotate_img(x, 15)),
        ("Horiz Flip",      lambda x: torch.flip(x, dims=[-1])),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    axes[0].imshow(tensor_to_numpy(orig_d))
    axes[0].set_title("Original (reference)", fontsize=11, fontweight="bold")
    axes[0].set_xticks([]); axes[0].set_yticks([])
    for sp in axes[0].spines.values():
        sp.set_edgecolor("#333"); sp.set_linewidth(2)

    THRESHOLD = 0.70
    for idx, (name, fn) in enumerate(mutations):
        ax = axes[idx + 1]
        mutated = fn(cam_d)
        sim = vgg_sim(orig_d, mutated)
        risky = sim > THRESHOLD
        color = "#c0392b" if risky else "#27ae60"
        tag   = "HIGH RISK" if risky else "LOW RISK"
        ax.imshow(tensor_to_numpy(mutated))
        ax.set_title("%s   CosSim=%.4f   %s" % (name, sim, tag),
                     fontsize=10, color=color, fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(color); sp.set_linewidth(2.5)

    fig.suptitle(
        "Probator - Perceptual Leakage Under 5 Attack Mutations   "
        "(CosSim > 0.70 means attacker can still infer content)",
        fontsize=12, fontweight="bold"
    )
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: %s" % save_path)


# ---------------------------------------------------------------------------
# Figure 3 – Metrics bar chart
# ---------------------------------------------------------------------------

def plot_metrics_summary(all_metrics, save_path):
    avg = lambda key: np.mean([m[key] for m in all_metrics])

    categories = ["PSNR (dB)", "SSIM", "L1 Loss"]
    cam_vals = [avg("cam_psnr"), avg("cam_ssim"), avg("cam_l1")]
    dec_vals = [avg("dec_psnr"), avg("dec_ssim"), avg("dec_l1")]
    mim_vals = [avg("mim_psnr"), avg("mim_ssim"), avg("mim_l1")]

    x = np.arange(len(categories))
    w = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))
    b1 = ax.bar(x - w, cam_vals, w, label="Camouflaged vs Original", color="#e67e22", alpha=0.85)
    b2 = ax.bar(x,     dec_vals, w, label="Auth Decoded vs Original", color="#27ae60", alpha=0.85)
    b3 = ax.bar(x + w, mim_vals, w, label="Mimicus Attempt vs Original", color="#c0392b", alpha=0.85)

    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax.annotate("%.3f" % h,
                        xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=12)
    ax.set_ylabel("Metric Value", fontsize=12)
    ax.set_title(
        "Pipeline Metrics Summary (averaged over all test samples)   "
        "Auth Decoder: high PSNR/SSIM    Mimicus: low PSNR/SSIM",
        fontsize=11, fontweight="bold"
    )
    ax.legend(fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: %s" % save_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Visual evaluation of full pipeline")
    parser.add_argument("--image",        default=None)
    parser.add_argument("--n-samples",    type=int,   default=1)
    parser.add_argument("--decoder-ckpt", default="checkpoints/best_decoder.pth")
    parser.add_argument("--encoded-dir",  default="data/coco_encoded")
    parser.add_argument("--clean-dir",    default="data/coco_clean")
    parser.add_argument("--out-dir",      default="out/eval")
    parser.add_argument("--steps",        type=int,   default=60)
    parser.add_argument("--epsilon",      type=float, default=0.3)
    parser.add_argument("--use-prebuilt", action="store_true",
                        help="Load camouflage from --encoded-dir instead of re-generating")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # ── collect image paths ──────────────────────────────────────────────────
    EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
    if args.image:
        image_paths = [args.image]
    else:
        all_imgs = sorted(
            os.path.join(args.clean_dir, f)
            for f in os.listdir(args.clean_dir)
            if os.path.splitext(f)[1].lower() in EXTS
        )
        if not all_imgs:
            raise FileNotFoundError("No images found in %s" % args.clean_dir)
        random.seed(42)
        image_paths = random.sample(all_imgs, min(args.n_samples, len(all_imgs)))

    print("Evaluating %d image(s): %s" % (len(image_paths),
          [os.path.basename(p) for p in image_paths]))

    # ── load models ──────────────────────────────────────────────────────────
    auth_decoder = StrongDecoderUNet().to(device)
    ckpt = torch.load(args.decoder_ckpt, map_location=device)
    auth_decoder.load_state_dict(ckpt.get("model_state_dict", ckpt))
    auth_decoder.eval()
    print("Auth decoder loaded from", args.decoder_ckpt)

    mimicus = Mimicus(auth_decoder=auth_decoder, device=str(device)).to(device)
    mimicus.eval()
    print("Mimicus loaded")

    from torchvision.models import resnet50, ResNet50_Weights
    resnet = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1).to(device).eval()

    # ── per-image inference ──────────────────────────────────────────────────
    originals, camouflaged_list, decoded_list, mimicus_list, metrics_list = [], [], [], [], []

    for img_path in image_paths:
        stem = os.path.splitext(os.path.basename(img_path))[0]
        print("\n--- Processing: %s ---" % stem)

        orig = load_image(img_path).to(device)

        if args.use_prebuilt:
            for ext in [".png", ".jpg", ".jpeg"]:
                cam_path = os.path.join(args.encoded_dir, stem + ext)
                if os.path.isfile(cam_path):
                    cam = load_image(cam_path).to(device)
                    print("  Loaded pre-built camouflage:", cam_path)
                    break
            else:
                print("  Pre-built not found, generating...")
                cam = generate_camouflaged_image(resnet, orig,
                      num_steps=args.steps, epsilon=args.epsilon).to(device)
        else:
            print("  Generating camouflage (%d steps)..." % args.steps)
            cam = generate_camouflaged_image(resnet, orig,
                  num_steps=args.steps, epsilon=args.epsilon).to(device)

        # Align orig to cam size (pre-built cams are 256x256; originals vary)
        if orig.shape[-2:] != cam.shape[-2:]:
            orig = F.interpolate(orig, size=cam.shape[-2:], mode="bilinear", align_corners=False)

        with torch.no_grad():
            decoded = torch.clamp(auth_decoder(cam), 0, 1)
            mim_out = torch.clamp(mimicus(cam), 0, 1)

        m = {
            "cam_psnr": psnr(cam, orig),   "cam_ssim": ssim_approx(cam, orig),   "cam_l1": l1_score(cam, orig),
            "dec_psnr": psnr(decoded, orig),"dec_ssim": ssim_approx(decoded, orig),"dec_l1": l1_score(decoded, orig),
            "mim_psnr": psnr(mim_out, orig),"mim_ssim": ssim_approx(mim_out, orig),"mim_l1": l1_score(mim_out, orig),
        }
        print("  Camouflage   PSNR=%.1f dB  SSIM=%.3f  L1=%.4f" % (m["cam_psnr"], m["cam_ssim"], m["cam_l1"]))
        print("  Auth Decoded PSNR=%.1f dB  SSIM=%.3f  L1=%.4f" % (m["dec_psnr"], m["dec_ssim"], m["dec_l1"]))
        print("  Mimicus      PSNR=%.1f dB  SSIM=%.3f  L1=%.4f" % (m["mim_psnr"], m["mim_ssim"], m["mim_l1"]))

        originals.append(orig.cpu())
        camouflaged_list.append(cam.cpu())
        decoded_list.append(decoded.cpu())
        mimicus_list.append(mim_out.cpu())
        metrics_list.append(m)

    # ── generate figures ─────────────────────────────────────────────────────
    print("\nGenerating figures...")

    plot_pipeline(originals, camouflaged_list, decoded_list, mimicus_list,
                  metrics_list,
                  save_path=os.path.join(args.out_dir, "1_pipeline_comparison.png"))

    plot_probator_mutations(originals[0], camouflaged_list[0], device,
                            save_path=os.path.join(args.out_dir, "2_probator_mutations.png"))

    plot_metrics_summary(metrics_list,
                         save_path=os.path.join(args.out_dir, "3_metrics_summary.png"))

    print("\nDone. Figures saved to %s/" % args.out_dir)


if __name__ == "__main__":
    main()
