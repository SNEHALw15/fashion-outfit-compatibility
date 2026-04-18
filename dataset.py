import os
import json
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
import torch

class PolyvoreDataset(Dataset):
    def __init__(self, json_path, image_dir, transform=None):
        # Load JSON data
        if isinstance(json_path, str):
            with open(json_path, 'r') as f:
                self.data = json.load(f)
        else:
            self.data = json_path  # already loaded JSON

        self.image_dir = image_dir
        self.transform = transform if transform else transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        outfit = self.data[idx]
        item_images = []

        for item in outfit["items"]:
            # Ensure item_id is fetched safely
            if isinstance(item, dict) and "item_id" in item:
                item_id = item["item_id"]
            elif isinstance(item, str):
                item_id = item
            else:
                raise ValueError(f"Unexpected item format: {item}")

            image_path = os.path.join(self.image_dir, item_id + ".jpg")
            try:
                image = Image.open(image_path).convert("RGB")
            except:
                image = Image.new("RGB", (224, 224), (0, 0, 0))

            image = self.transform(image)
            item_images.append(image)

        label = torch.tensor([outfit.get("label", 1)], dtype=torch.float32)
        return item_images, label
