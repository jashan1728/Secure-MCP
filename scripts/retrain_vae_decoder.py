# scripts/retrain_vae_decoder.py
"""
Retrains the VAEDecoder surrogate from scratch with sigmoid output.
Run ONCE before starting any new generation.
Saves to: checkpoints/best_decoder.pth  (overwrites old tanh version)
"""
# scripts/retrain_vae_decoder.py
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # adds MCP/ to path

import os, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
from adversarial.train_robust import VAEDecoder, ImagePairDataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

dataset = ImagePairDataset(
    clean_dir="data/coco_clean",
    encoded_dir="data/coco_encoded",
    image_size=256,
)
loader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=2)

model = VAEDecoder().to(device)
opt   = torch.optim.Adam(model.parameters(), lr=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)

os.makedirs("checkpoints", exist_ok=True)
best_loss = float("inf")

for epoch in range(1, 31):
    model.train()
    total = 0.0
    for clean, encoded, _ in loader:
        encoded, clean = encoded.to(device), clean.to(device)
        pred = model(encoded)
        loss = F.l1_loss(pred, clean) + 0.5 * F.mse_loss(pred, clean)
        opt.zero_grad(); loss.backward(); opt.step()
        total += loss.item()
    avg = total / len(loader)
    sched.step()
    print(f"Epoch {epoch:02d}/30  loss={avg:.4f}")
    if avg < best_loss:
        best_loss = avg
        torch.save(model.state_dict(), "checkpoints/best_decoder.pth")
        print(f"  Saved best checkpoint (loss={avg:.4f})")

print("Done. best_decoder.pth ready.")