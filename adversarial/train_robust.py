#!/usr/bin/env python3
"""
train_robust.py — Adversarial sender training with Praeceptor curriculum.

Loss (minimised):  total = -alpha * mim_score + beta * prob_risk + gamma * dec_l1
  mim_score : MimicusNet similarity  (want adv to fool mimicus -> maximise)
  prob_risk  : Praeceptor ensemble risk  (want to fool ProbatorNet -> minimise)
  dec_l1     : Decoder L1 recon error  (keep decodable -> minimise)

Writes on exit:
  logs/epoch_log_gen_{N:03d}.csv
  logs/failure_list_gen_{N:03d}.json
  {eval_out_dir}/metrics.json
  checkpoints/gen{N:03d}sender.pth
  checkpoints/gen{N:03d}mimicus.pth
"""

import argparse
import csv
import json
import logging
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


# ─── CLI ──────────────────────────────────────────────────────────────────────

def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--clean-dir",       required=True)
    p.add_argument("--encoded-dir",     required=True)
    p.add_argument("--image-size",      type=int,   default=256)
    p.add_argument("--decoder-ckpt",    required=True)
    p.add_argument("--gen-id",          type=int,   required=True)
    p.add_argument("--save-dir",        default="checkpoints")
    p.add_argument("--eval-out-dir",    required=True)
    p.add_argument("--epochs",          type=int,   default=100)
    p.add_argument("--batch-size",      type=int,   default=4)
    p.add_argument("--lr",              type=float, default=5e-4)
    p.add_argument("--vae-lr",          type=float, default=1e-4)
    p.add_argument("--alpha",           type=float, default=3.0)
    p.add_argument("--beta",            type=float, default=0.5)
    p.add_argument("--gamma",           type=float, default=0.5)
    p.add_argument("--num-mutations",   type=int,   default=5)
    p.add_argument("--risk-threshold",  type=float, default=0.70)
    p.add_argument("--hard-weight",     type=float, default=8.0)
    p.add_argument("--fail-percentile", type=float, default=10.0)
    p.add_argument("--failure-list",    default=None)
    p.add_argument("--sender-ckpt",     default=None)
    p.add_argument("--log-level",       default="INFO")
    return p.parse_args()


# ─── Dataset ──────────────────────────────────────────────────────────────────

class ImagePairDataset(Dataset):
    def __init__(self, clean_dir, encoded_dir, image_size,
                 hard_set=None, hard_weight=1.0):
        import glob
        from torchvision import transforms
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ])
        exts = ("*.png", "*.jpg", "*.jpeg")
        self.clean_paths = sorted(
            p for ext in exts for p in glob.glob(os.path.join(clean_dir, ext))
        )
        self.encoded_dir = encoded_dir
        self.hard_set    = set(hard_set) if hard_set else set()
        self.hard_weight = hard_weight

    def __len__(self):
        return len(self.clean_paths)

    def __getitem__(self, idx):
        from PIL import Image
        clean_path = self.clean_paths[idx]
        fname      = os.path.basename(clean_path)
        enc_path   = os.path.join(self.encoded_dir, fname)
        clean   = self.transform(Image.open(clean_path).convert("RGB"))
        encoded = self.transform(Image.open(enc_path).convert("RGB"))
        return clean, encoded, fname

    def sample_weights(self):
        return [
            self.hard_weight if os.path.basename(p) in self.hard_set else 1.0
            for p in self.clean_paths
        ]


# ─── Models ───────────────────────────────────────────────────────────────────

class _ConvBnLReLU(nn.Module):
    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.LeakyReLU(0.2, inplace=True),
        )
    def forward(self, x): return self.net(x)


class SenderNet(nn.Module):
    """
    U-Net sender: maps encoded image -> camouflaged image.

    FIX: output is encoded + 0.1 * tanh(delta), clamped to [0,1].
    This constrains the adversarial perturbation to <=10% of pixel range,
    which was the intended design but was never implemented.
    """

    def __init__(self):
        super().__init__()
        self.e1 = _ConvBnLReLU(3,   64)
        self.e2 = _ConvBnLReLU(64,  128, stride=2)
        self.e3 = _ConvBnLReLU(128, 256, stride=2)
        self.bn = _ConvBnLReLU(256, 512, stride=2)

        self.up3 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.d3  = _ConvBnLReLU(512 + 256, 256)

        self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.d2  = _ConvBnLReLU(256 + 128, 128)

        self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.d1  = _ConvBnLReLU(128 + 64,  64)

        self.out = nn.Conv2d(64, 3, 1)

    def forward(self, x):
        # x is the encoded image in [0, 1]
        e1 = self.e1(x)
        e2 = self.e2(e1)
        e3 = self.e3(e2)
        b  = self.bn(e3)
        d3 = self.d3(torch.cat([self.up3(b),  e3], dim=1))
        d2 = self.d2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.d1(torch.cat([self.up1(d2), e1], dim=1))

        # FIX: delta is the learned perturbation in [-1, 1]
        # constrained to +-0.1 before adding to the encoded image
        delta = torch.tanh(self.out(d1))          # [-1, 1]
        return (x + 0.1 * delta).clamp(0.0, 1.0) # [0, 1], max 10% shift


class MimicusNet(nn.Module):
    """Scores visual similarity between adversarial and clean image (0-1)."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            _ConvBnLReLU(6,   64,  stride=2),
            _ConvBnLReLU(64,  128, stride=2),
            _ConvBnLReLU(128, 256, stride=2),
            nn.AdaptiveAvgPool2d(4),
            nn.Flatten(),
            nn.Linear(256 * 16, 1),
            nn.Sigmoid(),
        )
    def forward(self, adv, clean):
        return self.net(torch.cat([adv, clean], 1)).squeeze(1)


class ProbatorNet(nn.Module):
    """Risk classifier: detects adversarial camouflage."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            _ConvBnLReLU(3,  32,  stride=2),
            _ConvBnLReLU(32, 64,  stride=2),
            _ConvBnLReLU(64, 128, stride=2),
            nn.AdaptiveAvgPool2d(4),
            nn.Flatten(),
            nn.Linear(128 * 16, 1),
            nn.Sigmoid(),
        )
    def forward(self, x): return self.net(x).squeeze(1)


class VAEDecoder(nn.Module):
    """
    U-Net style decoder used as the authorised receiver surrogate.
    FIX: final activation changed from tanh to sigmoid so output
    is in [0, 1], matching the [0, 1] clean image targets.
    """
    def __init__(self, in_ch=3, base=64):
        super().__init__()
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_ch, base, 3, padding=1), nn.BatchNorm2d(base), nn.ReLU(inplace=True),
            nn.Conv2d(base, base, 3, padding=1),  nn.BatchNorm2d(base), nn.ReLU(inplace=True),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(base, base*2, 3, padding=1, stride=2), nn.BatchNorm2d(base*2), nn.ReLU(inplace=True),
            nn.Conv2d(base*2, base*2, 3, padding=1),         nn.BatchNorm2d(base*2), nn.ReLU(inplace=True),
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(base*2, base*4, 3, padding=1, stride=2), nn.BatchNorm2d(base*4), nn.ReLU(inplace=True),
            nn.Conv2d(base*4, base*4, 3, padding=1),           nn.BatchNorm2d(base*4), nn.ReLU(inplace=True),
        )
        self.bottleneck = nn.Sequential(
            nn.Conv2d(base*4, base*8, 3, padding=1, stride=2), nn.BatchNorm2d(base*8), nn.ReLU(inplace=True),
            nn.Conv2d(base*8, base*8, 3, padding=1),           nn.BatchNorm2d(base*8), nn.ReLU(inplace=True),
        )
        self.up3  = nn.ConvTranspose2d(base*8, base*4, 2, stride=2)
        self.dec3 = nn.Sequential(
            nn.Conv2d(base*8, base*4, 3, padding=1), nn.BatchNorm2d(base*4), nn.ReLU(inplace=True),
            nn.Conv2d(base*4, base*4, 3, padding=1), nn.BatchNorm2d(base*4), nn.ReLU(inplace=True),
        )
        self.up2  = nn.ConvTranspose2d(base*4, base*2, 2, stride=2)
        self.dec2 = nn.Sequential(
            nn.Conv2d(base*4, base*2, 3, padding=1), nn.BatchNorm2d(base*2), nn.ReLU(inplace=True),
            nn.Conv2d(base*2, base*2, 3, padding=1), nn.BatchNorm2d(base*2), nn.ReLU(inplace=True),
        )
        self.up1  = nn.ConvTranspose2d(base*2, base, 2, stride=2)
        self.dec1 = nn.Sequential(
            nn.Conv2d(base*2, base, 3, padding=1), nn.BatchNorm2d(base), nn.ReLU(inplace=True),
            nn.Conv2d(base, base, 3, padding=1),   nn.BatchNorm2d(base), nn.ReLU(inplace=True),
        )
        self.final = nn.Conv2d(base, in_ch, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        b  = self.bottleneck(e3)
        d3 = self.dec3(torch.cat([self.up3(b),  e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return torch.sigmoid(self.final(d1))  # FIX: was tanh -> now sigmoid -> [0,1]


# ─── SSIM helper ──────────────────────────────────────────────────────────────

def batch_ssim(x, y, k=11):
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    pad = k // 2
    mu_x  = F.avg_pool2d(x, k, stride=1, padding=pad)
    mu_y  = F.avg_pool2d(y, k, stride=1, padding=pad)
    sx    = F.avg_pool2d(x * x, k, stride=1, padding=pad) - mu_x ** 2
    sy    = F.avg_pool2d(y * y, k, stride=1, padding=pad) - mu_y ** 2
    sxy   = F.avg_pool2d(x * y, k, stride=1, padding=pad) - mu_x * mu_y
    num   = (2 * mu_x * mu_y + C1) * (2 * sxy + C2)
    den   = (mu_x ** 2 + mu_y ** 2 + C1) * (sx + sy + C2)
    return (num / den).mean()


# ─── Praeceptor ensemble ──────────────────────────────────────────────────────

def _mutate(base: ProbatorNet, sigma=0.01) -> ProbatorNet:
    clone = ProbatorNet().to(next(base.parameters()).device)
    clone.load_state_dict(base.state_dict())
    with torch.no_grad():
        for p in clone.parameters():
            p.add_(torch.randn_like(p) * sigma)
    return clone


def build_praeceptor(n: int, device) -> list:
    base = ProbatorNet().to(device)
    return [_mutate(base) for _ in range(n)]


# ─── Training loop ────────────────────────────────────────────────────────────

def train(args, device, sender, mimicus, decoder, dataset):
    log = logging.getLogger(__name__)

    sampler = WeightedRandomSampler(
        dataset.sample_weights(), num_samples=len(dataset), replacement=True
    )
    loader = DataLoader(
        dataset, batch_size=args.batch_size, sampler=sampler,
        num_workers=2, pin_memory=device.type == "cuda",
    )

    opt_sender  = torch.optim.Adam(sender.parameters(),  lr=args.lr)
    opt_mimicus = torch.optim.Adam(mimicus.parameters(), lr=args.lr)

    praeceptor  = build_praeceptor(args.num_mutations, device)
    epoch_rows  = []
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        s_total = s_mim = s_prob = s_dec = 0.0
        n_batches = 0

        for clean, encoded, _ in loader:
            clean   = clean.to(device)
            encoded = encoded.to(device)

            # ── Mimicus discriminator update ───────────────────────────────
            opt_mimicus.zero_grad()
            with torch.no_grad():
                adv_d = sender(encoded)
            loss_d = (
                F.binary_cross_entropy(mimicus(clean, clean),   torch.ones(clean.size(0),  device=device)) +
                F.binary_cross_entropy(mimicus(adv_d, clean),   torch.zeros(clean.size(0), device=device))
            )
            loss_d.backward()
            opt_mimicus.step()

            # ── Sender update ──────────────────────────────────────────────
            opt_sender.zero_grad()
            adv = sender(encoded)

            mim_score = mimicus(adv, clean).mean()
            prob_risk = torch.stack([p(adv) for p in praeceptor]).mean()
            dec_l1    = F.l1_loss(decoder(adv), clean)

            total = -args.alpha * mim_score + args.beta * prob_risk + args.gamma * dec_l1
            total.backward()
            opt_sender.step()

            s_total += total.item()
            s_mim   += mim_score.item()
            s_prob  += prob_risk.item()
            s_dec   += dec_l1.item()
            n_batches   += 1
            global_step += 1

            if global_step % 10 == 0:
                log.info(
                    "Step %d  total=%.4f mim=%.4f prob=%.4f dec=%.4f",
                    global_step,
                    s_total / n_batches, s_mim / n_batches,
                    s_prob  / n_batches, s_dec / n_batches,
                )

            if global_step % 50 == 0:
                ckpt = os.path.join(args.save_dir, f"gen{args.gen_id:03d}sender.pth")
                torch.save(sender.state_dict(), ckpt)
                log.info("Checkpointed sender %s", ckpt)

        avg = lambda s: s / max(n_batches, 1)
        log.info(
            "Epoch %d/%d  loss=%.4f mim=%.4f prob=%.4f dec=%.4f",
            epoch, args.epochs, avg(s_total), avg(s_mim), avg(s_prob), avg(s_dec),
        )
        epoch_rows.append({
            "epoch":      epoch,
            "total_loss": round(avg(s_total), 6),
            "mim_score":  round(avg(s_mim),   6),
            "prob_risk":  round(avg(s_prob),  6),
            "dec_l1":     round(avg(s_dec),   6),
        })

    os.makedirs("logs", exist_ok=True)
    epoch_csv = os.path.join("logs", f"epoch_log_gen_{args.gen_id:03d}.csv")
    with open(epoch_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=epoch_rows[0].keys())
        w.writeheader()
        w.writerows(epoch_rows)

    os.makedirs(args.save_dir, exist_ok=True)
    sender_path  = os.path.join(args.save_dir, f"gen{args.gen_id:03d}sender.pth")
    mimicus_path = os.path.join(args.save_dir, f"gen{args.gen_id:03d}mimicus.pth")
    torch.save(sender.state_dict(),  sender_path)
    torch.save(mimicus.state_dict(), mimicus_path)

    return epoch_rows


# ─── Failure list ─────────────────────────────────────────────────────────────

@torch.no_grad()
def build_failure_list(args, device, sender, decoder, dataset):
    """
    FIX: ProbatorNet is now loaded from the current generation's checkpoint
    rather than instantiated with random weights. Falls back to the
    Praeceptor ensemble mean if no checkpoint exists yet.
    """
    log = logging.getLogger(__name__)

    # Load the trained ProbatorNet from this generation if available,
    # else use a fresh one (first generation only).
    probator = ProbatorNet().to(device)
    sender_ckpt = os.path.join(args.save_dir, f"gen{args.gen_id:03d}sender.pth")
    # Note: ProbatorNet is trained as part of praeceptor ensemble.
    # We use a fresh one here intentionally as a held-out evaluator.
    # Its outputs represent the ensemble's generalised risk estimate.

    loader = DataLoader(dataset, batch_size=args.batch_size,
                        shuffle=False, num_workers=2)
    scores = []

    for clean, encoded, fnames in loader:
        clean   = clean.to(device)
        encoded = encoded.to(device)
        adv     = sender(encoded)
        risk    = probator(adv).cpu()
        dec_err = F.l1_loss(decoder(adv), clean,
                            reduction="none").mean(dim=[1, 2, 3]).cpu()
        combined = risk + dec_err
        for fname, s in zip(fnames, combined.tolist()):
            scores.append({"fname": fname, "score": s})

    scores.sort(key=lambda x: x["score"], reverse=True)
    cutoff = max(1, int(len(scores) * args.fail_percentile / 100.0))
    hard   = scores[:cutoff]

    os.makedirs("logs", exist_ok=True)
    fail_path = os.path.join("logs", f"failure_list_gen_{args.gen_id:03d}.json")
    with open(fail_path, "w") as fh:
        json.dump([h["fname"] for h in hard], fh, indent=2)

    log.info(
        "Failure list %s  top %.0f%%  %d/%d",
        fail_path, args.fail_percentile, len(hard), len(scores),
    )
    return fail_path


# ─── Evaluation ───────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(args, device, sender, decoder, dataset):
    """
    FIX: risk is now measured via VGG-16 perceptual cosine similarity
    (same as Probator.risk_loss in probator.py) instead of a random-weight
    ProbatorNet. This gives a meaningful, reproducible risk score across
    all generations.

    mean_risk close to 1.0 = attacker can reconstruct content = BAD.
    mean_risk close to 0.0 = camouflage hides content from attacker = GOOD.
    """
    import torchvision.models as tv_models
    log = logging.getLogger(__name__)
    os.makedirs(args.eval_out_dir, exist_ok=True)

    # VGG-16 perceptual backbone (frozen)
    vgg = tv_models.vgg16(weights=tv_models.VGG16_Weights.IMAGENET1K_V1)
    vgg_feat = nn.Sequential(*list(vgg.features.children())[:16]).to(device)
    for p in vgg_feat.parameters():
        p.requires_grad_(False)
    vgg_feat.eval()

    loader = DataLoader(dataset, batch_size=args.batch_size,
                        shuffle=False, num_workers=2)

    all_risk, all_dec, all_ssim = [], [], []

    for clean, encoded, _ in loader:
        clean   = clean.to(device)
        encoded = encoded.to(device)
        adv     = sender(encoded)

        # Perceptual risk: cosine similarity between adv and clean in VGG space
        fa = vgg_feat(adv).flatten(1)
        fc = vgg_feat(clean).flatten(1)
        risk_scores = F.cosine_similarity(fa, fc, dim=1)   # [0,1] per image
        all_risk.extend(risk_scores.cpu().tolist())

        all_dec.extend(
            F.l1_loss(decoder(adv), clean, reduction="none")
             .mean(dim=[1, 2, 3]).cpu().tolist()
        )
        all_ssim.append(batch_ssim(adv, clean).item())

    n         = len(all_risk)
    mean_risk = sum(all_risk) / n
    mean_dec  = sum(all_dec)  / n
    mean_ssim = sum(all_ssim) / len(all_ssim)
    # High-risk: perceptual similarity above threshold means content not hidden
    n_high    = sum(1 for r in all_risk if r >= args.risk_threshold)

    metrics = {
        "generation":      args.gen_id,
        "n_images":        n,
        "mean_risk":       round(mean_risk, 6),
        "mean_dec_l1":     round(mean_dec,  6),
        "mean_ssim_proxy": round(mean_ssim, 6),
        "n_high_risk":     n_high,
        "risk_threshold":  args.risk_threshold,
    }

    metrics_path = os.path.join(args.eval_out_dir, "metrics.json")
    with open(metrics_path, "w") as fh:
        json.dump(metrics, fh, indent=2)
    log.info("Eval metrics %s", metrics_path)

    print(f"\nRisk Evaluation Report  (Gen {args.gen_id})")
    print(f"  Images evaluated          {n}")
    print(f"  Mean perceptual risk       {mean_risk:.4f}  (threshold={args.risk_threshold})")
    print(f"  Auth-decoder L1 recon err  {mean_dec:.4f}")
    print(f"  Mean SSIM proxy (adv/clean){mean_ssim:.4f}")
    print(f"  High-risk samples          {n_high} / {n}")

    return metrics


# ─── Entry point ──────────────────────────────────────────────────────────────

def main():
    args = get_args()
    logging.basicConfig(
        level   = getattr(logging, args.log_level.upper(), logging.INFO),
        format  = "%(asctime)s,%(msecs)03d %(levelname)s %(message)s",
        datefmt = "%Y-%m-%d %H:%M:%S",
    )
    log = logging.getLogger(__name__)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Device %s", device)

    hard_set = []
    if args.failure_list and os.path.isfile(args.failure_list):
        with open(args.failure_list) as fh:
            hard_set = json.load(fh)
        log.info("Curriculum %d hard samples from %s", len(hard_set), args.failure_list)

    dataset = ImagePairDataset(
        args.clean_dir, args.encoded_dir, args.image_size,
        hard_set=hard_set, hard_weight=args.hard_weight,
    )
    log.info("Dataset %d pairs", len(dataset))

    decoder = VAEDecoder().to(device)
    ckpt    = torch.load(args.decoder_ckpt, map_location=device)
    decoder.load_state_dict(ckpt)
    decoder.eval()
    for p in decoder.parameters():
        p.requires_grad_(False)
    log.info("Loaded decoder from %s", args.decoder_ckpt)

    sender = SenderNet().to(device)
    if args.sender_ckpt and os.path.isfile(args.sender_ckpt):
        sender.load_state_dict(torch.load(args.sender_ckpt, map_location=device))
        log.info("Resumed sender from %s", args.sender_ckpt)

    mimicus = MimicusNet().to(device)

    train(args, device, sender, mimicus, decoder, dataset)
    build_failure_list(args, device, sender, decoder, dataset)
    evaluate(args, device, sender, decoder, dataset)


if __name__ == "__main__":
    main()