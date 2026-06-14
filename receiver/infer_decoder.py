import os
import torch
from PIL import Image
from torchvision import transforms

from .decoder_model import StrongDecoderUNet


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    model = StrongDecoderUNet().to(device)
    model.load_state_dict(torch.load("checkpoints/best_decoder.pth", map_location=device))
    model.eval()

    size = 256

    transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor()
    ])

    to_pil = transforms.ToPILImage()

    encoded_dir = "data/coco_encoded"
    clean_dir = "data/coco_clean"

    files = sorted([
        f for f in os.listdir(encoded_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ])[:10]   # 🔥 first 10 images

    os.makedirs("out/final", exist_ok=True)

    for img_name in files:
        encoded_path = os.path.join(encoded_dir, img_name)
        clean_path = os.path.join(clean_dir, img_name)

        encoded_img = Image.open(encoded_path).convert("RGB")
        clean_img = Image.open(clean_path).convert("RGB").resize((size, size))

        x = transform(encoded_img).unsqueeze(0).to(device)

        with torch.no_grad():
            y = model(x).squeeze(0).cpu()

        decoded_img = to_pil(y)
        encoded_img = encoded_img.resize((size, size))

        canvas = Image.new("RGB", (size * 3, size))
        canvas.paste(clean_img, (0, 0))
        canvas.paste(encoded_img, (size, 0))
        canvas.paste(decoded_img, (size * 2, 0))

        out_path = os.path.join("out/final", f"comparison_{img_name}")
        canvas.save(out_path)
        print("Saved:", out_path)


if __name__ == "__main__":
    main()