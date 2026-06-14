"""
adversarial/praeceptor.py
-------------------------
Controller / Self-Correcting Loop agent.

Design note (important for the new structure)
---------------------------------------------
Your updated jadena_camouflage.py creates a *fresh* PolynomialExposure per
image during inference.  That is correct for the per-image optimisation loop
used in build_pairs.py.

For robust TRAINING, however, we need one PERSISTENT PolynomialExposure whose
parameters are updated by the Praeceptor over many batches via standard
back-propagation.  The Praeceptor therefore owns its own sender module.  After
robust training, that module is saved to 'checkpoints/robust_sender.pth' and
jadena_camouflage.py loads it automatically.

Three-term loss
---------------
  L_total = -α · L_mimicus  +  β · L_probator  +  γ · L_decoder

  L_mimicus   L1( Mimicus(cam), orig )
              → want HIGH (imitator fails = camouflage is opaque)
              → sign is NEGATIVE so minimising L_total maximises hardness

  L_probator  CosSim_VGG( cam, orig )
              → want LOW (no perceptual leakage under mutation attacks)

  L_decoder   L1( AuthDecoder(cam), orig )
              → want LOW (legitimate receiver still reconstructs correctly)

Compatible with
---------------
  receiver/decoder_model.py :: StrongDecoderUNet
  sender/exposure.py        :: PolynomialExposure
  checkpoints/best_decoder.pth  (authorised decoder)
  checkpoints/robust_sender.pth (output of this training)
"""

import logging
import os
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


@dataclass
class PraeceptorConfig:
    alpha: float = 2.0          # Weight: Mimicus leakage penalty
    beta: float = 0.5           # Weight: Probator perceptual risk
    gamma: float = 0.8          # Weight: authorised decoder quality
    lr: float = 5e-4            # Adam lr for sender (PolynomialExposure)
    log_every: int = 10         # Log metrics every N steps
    save_every: int = 50        # Checkpoint sender every N steps
    checkpoint_path: str = "checkpoints/robust_sender.pth"
    image_size: int = 256       # Must match DecoderPairDataset image_size


class Praeceptor:
    """
    Integrates Mimicus + Probator feedback to update sender strategy θ.

    Parameters
    ----------
    sender : PolynomialExposure
        The persistent sender model whose parameters θ are updated.
        Created externally so it can be reused across calls.
    auth_decoder : StrongDecoderUNet
        Frozen legitimate receiver — rewards camouflage that can still be
        decoded by the authorised party.
    mimicus : Mimicus
        Adversarial imitator pool.
    probator : Probator
        Red-team probe.
    config : PraeceptorConfig
    device : str
    """

    def __init__(
        self,
        sender: nn.Module,
        auth_decoder: nn.Module,
        mimicus: nn.Module,
        probator: nn.Module,
        config: Optional[PraeceptorConfig] = None,
        device: str = "cpu",
    ):
        self.cfg = config or PraeceptorConfig()
        self.device = device

        self.sender = sender.to(device)
        self.auth_decoder = auth_decoder.to(device)
        self.mimicus = mimicus.to(device)
        self.probator = probator.to(device)

        # Freeze receiver and mimicus pool member 0 (auth decoder)
        self.auth_decoder.eval()
        for p in self.auth_decoder.parameters():
            p.requires_grad_(False)

        # Only sender (PolynomialExposure) parameters are trained
        self.optimizer = torch.optim.Adam(
            self.sender.parameters(), lr=self.cfg.lr
        )

        os.makedirs(os.path.dirname(self.cfg.checkpoint_path), exist_ok=True)

        self.step_count = 0
        self.history = []

    # ------------------------------------------------------------------
    def _apply_sender(self, orig_img: torch.Tensor) -> torch.Tensor:
        """
        Differentiable forward pass through the persistent PolynomialExposure.

        Unlike jadena_camouflage.generate_camouflaged_image (which re-creates
        PolynomialExposure every call and runs an inner optimisation loop),
        this is a single forward pass so gradients flow directly back to
        self.sender.parameters() in O(1) time per batch step.
        """
        H, W = orig_img.shape[-2], orig_img.shape[-1]
        # Resize sender offset map if image size changed
        if self.sender.H != H or self.sender.W != W:
            self.sender.H = H
            self.sender.W = W
            self.sender.offset_map = nn.Parameter(
                torch.zeros(1, 1, H, W, device=self.device)
            )
        cam = self.sender(orig_img)
        return torch.clamp(cam, 0.0, 1.0)

    # ------------------------------------------------------------------
    def step(self, orig_img: torch.Tensor) -> dict:
        """
        One Praeceptor update step.

        Parameters
        ----------
        orig_img : Tensor  (B, 3, H, W) values [0, 1], on self.device

        Returns
        -------
        dict of scalar metrics for logging/monitoring.
        """
        self.sender.train()
        self.optimizer.zero_grad()

        # 1. Apply sender to get camouflaged batch
        cam_img = self._apply_sender(orig_img)

        # 2. Mimicus tries to imitate  → higher L1 = harder to crack (good)
        mimic_out  = self.mimicus(cam_img)
        l_mimicus  = F.l1_loss(mimic_out, orig_img)

        # 3. Probator measures perceptual leakage  → lower CosSim = less leakage
        l_probator = self.probator.risk_loss(cam_img, orig_img)

        # 4. Authorised decoder must still reconstruct correctly
        auth_out  = self.auth_decoder(cam_img)
        l_decoder = F.l1_loss(auth_out, orig_img)

        # 5. Combined loss (minimise this)
        #    -α·L_mim  → maximise imitation difficulty
        #    +β·L_prob → minimise perceptual leakage
        #    +γ·L_dec  → keep authorised decoder working
        loss = (
            -self.cfg.alpha * l_mimicus
            + self.cfg.beta  * l_probator
            + self.cfg.gamma * l_decoder
        )
        loss.backward()
        self.optimizer.step()

        metrics = {
            "step":       self.step_count,
            "loss":       loss.item(),
            "l_mimicus":  l_mimicus.item(),
            "l_probator": l_probator.item(),
            "l_decoder":  l_decoder.item(),
        }
        self.history.append(metrics)
        self.step_count += 1

        if self.step_count % self.cfg.log_every == 0:
            logger.info(
                "[Praeceptor step %d]  total=%.4f  mim=%.4f  prob=%.4f  dec=%.4f",
                self.step_count,
                metrics["loss"],
                metrics["l_mimicus"],
                metrics["l_probator"],
                metrics["l_decoder"],
            )

        if self.step_count % self.cfg.save_every == 0:
            torch.save(self.sender.state_dict(), self.cfg.checkpoint_path)
            logger.info(
                "Checkpointed robust sender → %s", self.cfg.checkpoint_path
            )

        return metrics

    # ------------------------------------------------------------------
    def get_risk_report(
        self, orig_img: torch.Tensor
    ) -> dict:
        """
        Full Probator probe without gradient updates.
        Call this after training to measure final sender robustness.
        """
        self.sender.eval()
        with torch.no_grad():
            cam = self._apply_sender(orig_img)
            orig_img_dev = orig_img.to(self.device)
        return self.probator.probe(cam, orig_img_dev)
