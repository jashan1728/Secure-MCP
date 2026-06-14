"""
receiver/decoder_model.py
--------------------------
StrongDecoderUNet — architecture reverse-engineered from checkpoint keys:
  - 3 encoder stages  (enc1 / enc2 / enc3)          — no enc4
  - bottleneck        256 → 512                      — not 512 → 1024
  - 3 decoder stages  (up3/dec3 / up2/dec2 / up1/dec1)
  - output layer named  "final"                      — not "head"
  - Conv2d bias=True  (default)                      — matches checkpoint bias keys
  - _pad_to() on every skip-cat                      — fixes odd-dimension size mismatch
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _pad_to(x, target):
    """Pad x so its H×W matches target. Fixes off-by-one from odd input dims."""
    dh = target.size(2) - x.size(2)
    dw = target.size(3) - x.size(3)
    if dh == 0 and dw == 0:
        return x
    return F.pad(x, [dw // 2, dw - dw // 2,
                     dh // 2, dh - dh // 2])


def _conv_block(in_ch, out_ch):
    """Two Conv-BN-ReLU layers.  bias=True (default) to match trained checkpoint."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1),   # bias=True  ← matches checkpoint
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1),   # bias=True
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


# ---------------------------------------------------------------------------
# StrongDecoderUNet
# ---------------------------------------------------------------------------

class StrongDecoderUNet(nn.Module):
    """
    3-stage U-Net decoder.

    Encoder  : 3→64 (enc1) → 128 (enc2) → 256 (enc3)
    Bottleneck: 256→512
    Decoder  : up3/dec3 → up2/dec2 → up1/dec1
    Head     : self.final  (Conv2d 64→3, named "final" to match checkpoint)
    """

    def __init__(self):
        super().__init__()

        # ── encoder ──────────────────────────────────────────────────────────
        self.enc1 = _conv_block(3,   64)
        self.enc2 = _conv_block(64,  128)
        self.enc3 = _conv_block(128, 256)
        self.pool = nn.MaxPool2d(2, 2)

        # ── bottleneck  256 → 512  ───────────────────────────────────────────
        self.bottleneck = _conv_block(256, 512)

        # ── decoder ──────────────────────────────────────────────────────────
        self.up3  = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = _conv_block(256 + 256, 256)

        self.up2  = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = _conv_block(128 + 128, 128)

        self.up1  = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = _conv_block(64  + 64,  64)

        # ── output head  (must be named "final" to match checkpoint) ─────────
        self.final = nn.Conv2d(64, 3, 1)

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)                      # (B,  64, H,   W  )
        e2 = self.enc2(self.pool(e1))           # (B, 128, H/2, W/2)
        e3 = self.enc3(self.pool(e2))           # (B, 256, H/4, W/4)

        # Bottleneck
        b  = self.bottleneck(self.pool(e3))     # (B, 512, H/8, W/8)

        # Decoder — _pad_to fixes any off-by-one from odd H or W
        d3 = self.up3(b)
        d3 = self.dec3(torch.cat([_pad_to(d3, e3), e3], dim=1))

        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([_pad_to(d2, e2), e2], dim=1))

        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([_pad_to(d1, e1), e1], dim=1))

        return torch.sigmoid(self.final(d1))
