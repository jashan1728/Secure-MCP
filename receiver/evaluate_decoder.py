import os
import torch
from PIL import Image
from torchvision import transforms
import math

from .decoder_model import StrongDecoderUNet


def psnr(img1, img2):
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0:
        return 100
    return 20 * torch.log10(1.0 / torch.sqrt(mse))


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = StrongDecoderUNet().to(device)
    model.load_state_dict(torch.load("checkpoints/best_decoder.pth", map_location=device))
    model.eval()

    size = 256

    transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor()
    ])

    encoded_dir = "data/coco_encoded"
    clean_dir = "data/coco_clean"

    files = sorted(os.listdir(encoded_dir))[:50]

    total_psnr = 0

    for img_name in files:
        enc_path = os.path.join(encoded_dir, img_name)
        tgt_path = os.path.join(clean_dir, img_name)

        enc = transform(Image.open(enc_path).convert("RGB")).unsqueeze(0).to(device)
        tgt = transform(Image.open(tgt_path).convert("RGB")).unsqueeze(0).to(device)

        with torch.no_grad():
            pred = model(enc)

        total_psnr += psnr(pred, tgt).item()

    avg_psnr = total_psnr / len(files)
    print("Average PSNR:", avg_psnr)


if __name__ == "__main__":
    main()