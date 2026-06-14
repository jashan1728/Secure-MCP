import os
import torch
from PIL import Image
from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights

from sender.jadena_camouflage import generate_camouflaged_image

clean_dir = "data/coco_clean"
encoded_dir = "data/coco_encoded"

os.makedirs(encoded_dir, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

print("Loading ResNet-50 feature extractor...")
model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1).to(device).eval()

transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])

to_pil = transforms.ToPILImage()

files = sorted([
    f for f in os.listdir(clean_dir)
    if f.lower().endswith((".png", ".jpg", ".jpeg"))
])

for i, name in enumerate(files, 1):
    in_path = os.path.join(clean_dir, name)
    out_path = os.path.join(encoded_dir, name)

    img = Image.open(in_path).convert("RGB")
    x = transform(img).unsqueeze(0).to(device)  # (1,3,H,W)

    with torch.enable_grad():
        cam = generate_camouflaged_image(
            model=model,
            img=x,
            num_steps=40,      # start smaller for speed
            epsilon=0.25,
            step_size=0.02,
            degree=2,
            save_intermediates=False
        )

    cam_img = to_pil(cam.squeeze(0).cpu())
    cam_img.save(out_path)

    if i % 10 == 0 or i == len(files):
        print(f"Saved {i}/{len(files)}: {out_path}")

print("Encoded dataset created with Jadena camouflage")