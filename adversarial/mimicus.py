"""
adversarial/mimicus.py
----------------------
Simulates an unauthorised attacker who tries to reconstruct the original
image from the camouflaged image using an ensemble of two decoders.

L_mimicus (high = attacker fails = good for sender).

Changes from previous version
------------------------------
- __init__ now accepts  decoder_ckpt  and  use_vae  to match train_robust.py call
- LightVAEDecoder latent_ch raised 128 → 256 (stronger adversary arm)
- vae_decoder left fully trainable so train_robust.py can update it separately
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Lightweight VAE-style attacker arm   (stronger: latent_ch=256)
# ---------------------------------------------------------------------------

class LightVAEDecoder(nn.Module):
    def __init__(self, latent_ch=256):          # was 128
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(3,   64,  3, 2, 1), nn.ReLU(),
            nn.Conv2d(64,  128, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(128, latent_ch, 3, 2, 1), nn.ReLU(),
        )
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(latent_ch, 128, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(128, 64,   4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(64,  3,    4, 2, 1), nn.Sigmoid(),
        )

    def forward(self, x):
        return self.dec(self.enc(x))


# ---------------------------------------------------------------------------
# Mimicus
# ---------------------------------------------------------------------------

class Mimicus(nn.Module):
    """
    Parameters
    ----------
    auth_decoder  : StrongDecoderUNet instance (optional).
                    Pass an already-loaded decoder to avoid double disk I/O.
    decoder_ckpt  : alias for ckpt_path; used by train_robust.py CLI.
    ckpt_path     : path to best_decoder.pth; used when auth_decoder is None.
    use_vae       : bool — include LightVAEDecoder arm (default True).
    device        : str
    """

    def __init__(self,
                 auth_decoder=None,
                 decoder_ckpt=None,
                 ckpt_path="checkpoints/best_decoder.pth",
                 use_vae=True,
                 device="cpu"):
        super().__init__()
        self.device  = device
        self.use_vae = use_vae

        # decoder_ckpt is an alias accepted from train_robust.py
        resolved_ckpt = decoder_ckpt or ckpt_path

        # ── arm 1: authorised decoder (worst-case attacker, frozen) ──────────
        if auth_decoder is not None:
            self.auth_decoder = auth_decoder
        else:
            from receiver.decoder_model import StrongDecoderUNet
            self.auth_decoder = StrongDecoderUNet()
            ckpt = torch.load(resolved_ckpt, map_location=device)
            self.auth_decoder.load_state_dict(ckpt.get("model_state_dict", ckpt))

        self.auth_decoder.eval()
        for p in self.auth_decoder.parameters():
            p.requires_grad_(False)

        # ── arm 2: VAE decoder (trainable — updated by train_robust.py) ──────
        self.vae_decoder = LightVAEDecoder() if use_vae else None

        # ── learnable ensemble blend weight ───────────────────────────────────
        self.blend = nn.Parameter(torch.tensor(0.5))

    def forward(self, x_cam):
        with torch.no_grad():
            out_auth = self.auth_decoder(x_cam)

        if self.use_vae and self.vae_decoder is not None:
            out_vae = self.vae_decoder(x_cam)
            if out_vae.shape != out_auth.shape:
                out_vae = F.interpolate(out_vae, size=out_auth.shape[-2:],
                                        mode="bilinear", align_corners=False)
            w = torch.sigmoid(self.blend)
            out = w * out_auth + (1.0 - w) * out_vae
        else:
            out = out_auth

        return torch.clamp(out, 0.0, 1.0)

    def imitation_loss(self, x_cam, x_orig):
        """L1 distance between ensemble reconstruction and original.
        HIGH = attacker failed = GOOD for the sender."""
        return F.l1_loss(self.forward(x_cam), x_orig)