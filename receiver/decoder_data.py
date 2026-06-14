import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class DecoderPairDataset(Dataset):
    """
    Loads (camouflaged, clean) image pairs for decoder training.

    Attributes
    ----------
    image_paths : list[str]
        Full paths to encoded images — required by the curriculum sampler
        in train_robust.py so it can build a per-filename weight vector.
    """

    def __init__(self, encoded_dir, target_dir, image_size=128):
        self.encoded_dir = encoded_dir
        self.target_dir  = target_dir
        self.files = sorted([
            f for f in os.listdir(encoded_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ])

        # Full paths exposed so curriculum sampler can map filename → weight
        self.image_paths = [
            os.path.join(encoded_dir, f) for f in self.files
        ]

        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        name = self.files[idx]

        enc_path = os.path.join(self.encoded_dir, name)
        tgt_path = os.path.join(self.target_dir,  name)

        enc = Image.open(enc_path).convert("RGB")
        tgt = Image.open(tgt_path).convert("RGB")

        return self.transform(enc), self.transform(tgt), name
