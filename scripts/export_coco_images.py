from datasets import load_dataset
import os

dataset = load_dataset(
    "shunk031/MSCOCO",
    "2014-captions",
    split="train[:2000]",
    trust_remote_code=True
)

out_dir = "data/coco_clean"
os.makedirs(out_dir, exist_ok=True)

for i, sample in enumerate(dataset):
    img = sample["image"].convert("RGB")
    img.save(os.path.join(out_dir, f"img_{i:06d}.png"))

print(f"Saved {len(dataset)} images to {out_dir}")