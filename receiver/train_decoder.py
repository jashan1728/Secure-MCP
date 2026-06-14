import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision.models import vgg16, VGG16_Weights

from .decoder_data import DecoderPairDataset
from .decoder_model import StrongDecoderUNet


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    # ================= DATA =================
    dataset = DecoderPairDataset(
        encoded_dir="data/coco_encoded",
        target_dir="data/coco_clean",
        image_size=256
    )

    total_size = len(dataset)
    train_size = int(0.9 * total_size)
    val_size = total_size - train_size

    train_set, val_set = random_split(dataset, [train_size, val_size])

    print("Creating DataLoaders with batch_size=4, num_workers=0")

    train_loader = DataLoader(
        train_set,
        batch_size=4,
        shuffle=True,
        num_workers=0,
        pin_memory=False
    )

    val_loader = DataLoader(
        val_set,
        batch_size=4,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )

    # ================= MODEL =================
    model = StrongDecoderUNet().to(device)

    # ================= LOSSES =================
    l1_loss = nn.L1Loss()
    smooth_l1 = nn.SmoothL1Loss()

    # 🔥 VGG perceptual network
    vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features[:16].to(device).eval()
    for p in vgg.parameters():
        p.requires_grad = False

    # ================= OPTIMIZER =================
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )

    os.makedirs("checkpoints", exist_ok=True)

    best_val_loss = float("inf")
    num_epochs = 60

    # ================= TRAINING =================
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0

        for enc, tgt, _ in train_loader:
            enc = enc.to(device)
            tgt = tgt.to(device)

            pred = model(enc)

            # pixel losses
            loss_l1 = l1_loss(pred, tgt)
            loss_smooth = smooth_l1(pred, tgt)

            # perceptual loss
            feat_pred = vgg(pred)
            feat_tgt = vgg(tgt)
            loss_perc = l1_loss(feat_pred, feat_tgt)

            # total loss
            loss = 0.5 * loss_l1 + 0.2 * loss_smooth + 0.3 * loss_perc

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # ================= VALIDATION =================
        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for enc, tgt, _ in val_loader:
                enc = enc.to(device)
                tgt = tgt.to(device)

                pred = model(enc)

                loss_l1 = l1_loss(pred, tgt)
                loss_smooth = smooth_l1(pred, tgt)

                feat_pred = vgg(pred)
                feat_tgt = vgg(tgt)
                loss_perc = l1_loss(feat_pred, feat_tgt)

                loss = 0.5 * loss_l1 + 0.2 * loss_smooth + 0.3 * loss_perc

                val_loss += loss.item()

        val_loss /= len(val_loader)
        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch [{epoch+1}/{num_epochs}] "
            f"Train Loss: {train_loss:.4f}  "
            f"Val Loss: {val_loss:.4f}  "
            f"LR: {current_lr:.6f}"
        )

        # ================= SAVE BEST =================
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "checkpoints/best_decoder.pth")
            print("Saved best model")


if __name__ == "__main__":
    main()