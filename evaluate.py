import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import json

from models import OutfitScoringModel
from dataset import PolyvoreDataset

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🔥 Using device: {DEVICE}")

# Load model
model = OutfitScoringModel()
model.load_state_dict(torch.load("model.pt", map_location=DEVICE))
model.to(DEVICE)
model.eval()

# Load dataset
with open("train_with_negatives.json", "r") as f:
    data = json.load(f)

image_dir = "C:/Users/dream/Datasets/polyvore_kaggle/polyvore_outfits/images"
dataset = PolyvoreDataset(data, image_dir=image_dir)
loader = DataLoader(dataset, batch_size=1, shuffle=False)

# Evaluation
correct = 0
total = 0

with torch.no_grad():
    for images, label in tqdm(loader, desc="Evaluating"):
        # 🔥 Unwrap outer batch dimension
        images = [img.to(DEVICE) for img in images[0]]
        label = label.to(DEVICE).float()

        output = model(images)
        pred = torch.round(output)
        correct += (pred == label).sum().item()
        total += 1

accuracy = correct / total
print(f"✅ Evaluation Accuracy: {accuracy * 100:.2f}%")
