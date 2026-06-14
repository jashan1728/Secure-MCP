"""
adversarial/probator.py
-----------------------
Red-Teaming / Decipherability Risk agent.

The Probator generates a bank of realistic mutations (noise, brightness,
JPEG-like compression, rotation, flip) on the camouflaged image, then
measures how perceptually similar each mutated image remains to the ORIGINAL
using VGG-16 pool3 features (same backbone used in your train_decoder.py
perceptual loss).

Why mutations?
--------------
A real attacker rarely sees the raw camouflaged file.  They may receive a
re-compressed, brightness-adjusted, or geometrically cropped version.  The
Probator checks that the camouflage survives these real-world distortions
and still hides semantic content from uninvited observers.

Risk score
----------
Returns a scalar in [0, 1].  Values > risk_threshold (default 0.70) are
flagged as HIGH RISK.

Compatible with
---------------
  torchvision.models.vgg16 (same as train_decoder.py)
  New folder layout: checkpoints/best_decoder.pth
"""

import random

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms.functional as TF


# ---------------------------------------------------------------------------
# Perceptual similarity backbone – VGG-16 up to pool3
# (same slice used in train_decoder.py for training consistency)
# ---------------------------------------------------------------------------
class PerceptualSimilarity(nn.Module):
    """VGG-16 features[:16] for perceptual distance measurement."""

    def __init__(self):
        super().__init__()
        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        self.features = nn.Sequential(*list(vgg.features.children())[:16])
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)

    def cosine_similarity(
        self, a: torch.Tensor, b: torch.Tensor
    ) -> torch.Tensor:
        fa = self.forward(a).flatten(1)
        fb = self.forward(b).flatten(1)
        return F.cosine_similarity(fa, fb, dim=1).mean()


# ---------------------------------------------------------------------------
# Mutation helpers
# ---------------------------------------------------------------------------
def _gaussian_noise(img: torch.Tensor, std: float = 0.05) -> torch.Tensor:
    return torch.clamp(img + torch.randn_like(img) * std, 0.0, 1.0)


def _brightness(img: torch.Tensor, factor: float = 1.3) -> torch.Tensor:
    return torch.clamp(img * factor, 0.0, 1.0)


def _jpeg_approx(img: torch.Tensor, quality: int = 60) -> torch.Tensor:
    """Simulate lossy compression via Gaussian blur + requantisation."""
    blurred = TF.gaussian_blur(img, kernel_size=3, sigma=1.5)
    step = 1.0 / quality
    return torch.clamp(torch.round(blurred / step) * step, 0.0, 1.0)


def _rotate(img: torch.Tensor, angle: float = 5.0) -> torch.Tensor:
    a = random.uniform(-angle, angle)
    return TF.rotate(img, a)


def _hflip(img: torch.Tensor) -> torch.Tensor:
    return TF.hflip(img)


MUTATION_BANK = [_gaussian_noise, _brightness, _jpeg_approx, _rotate, _hflip]


# ---------------------------------------------------------------------------
# Probator agent
# ---------------------------------------------------------------------------
class Probator(nn.Module):
    """
    Red-team probe for semantic leakage under mutation attacks.

    Parameters
    ----------
    num_mutations : int
        Number of mutations sampled per probe call.
    risk_threshold : float
        Cosine similarity above this is flagged HIGH RISK.
    device : str
    """

    def __init__(
        self,
        num_mutations: int = 5,
        risk_threshold: float = 0.70,
        device: str = "cpu",
    ):
        super().__init__()
        self.num_mutations = num_mutations
        self.risk_threshold = risk_threshold
        self.perceptual = PerceptualSimilarity().to(device)
        self.device = device

    @torch.no_grad()
    def probe(
        self, cam_img: torch.Tensor, orig_img: torch.Tensor
    ) -> dict:
        """
        Probe a camouflaged batch without gradient tracking.

        Returns
        -------
        dict with keys:
          'risk_scores'   – Tensor (B,) max similarity across mutations
          'high_risk'     – BoolTensor (B,) True if threshold exceeded
          'mean_risk'     – float, batch-level summary
          'mutation_sims' – list[float], per-mutation similarities
        """
        mutations = random.sample(
            MUTATION_BANK, min(self.num_mutations, len(MUTATION_BANK))
        )
        sim_list = []
        for mutate in mutations:
            mutant = mutate(cam_img.clone())
            sim = self.perceptual.cosine_similarity(mutant, orig_img)
            sim_list.append(sim.item())

        max_sim = max(sim_list)
        risk_scores = torch.tensor(
            [max_sim] * cam_img.size(0), device=self.device
        )
        high_risk = risk_scores > self.risk_threshold

        return {
            "risk_scores": risk_scores,
            "high_risk": high_risk,
            "mean_risk": float(risk_scores.mean()),
            "mutation_sims": sim_list,
        }

    def risk_loss(
        self, cam_img: torch.Tensor, orig_img: torch.Tensor
    ) -> torch.Tensor:
        """
        Differentiable perceptual similarity between raw cam and original.
        Used by Praeceptor for gradient-based tightening.
        (Gradients flow through cam_img into PolynomialExposure parameters.)
        """
        fa = self.perceptual(cam_img).flatten(1)
        fb = self.perceptual(orig_img).flatten(1)
        return F.cosine_similarity(fa, fb, dim=1).mean()
