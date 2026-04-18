import sys
import json
import torch
import os
from PIL import Image
from torchvision import transforms
from models import OutfitScoringModel

# ----- Config -----
image_dir = "C:/Users/dream/Datasets/polyvore_kaggle/polyvore_outfits/images"
json_path = "C:/Users/dream/Datasets/polyvore_kaggle/polyvore_outfits/disjoint/test.json"
model_path = "model.pt"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----- Load set_id -----
if len(sys.argv) != 2:
    print("Usage: python test_outfit_from_setid.py <set_id>")
    sys.exit(1)

set_id = sys.argv[1]

# ----- Load data -----
with open(json_path, 'r') as f:
    data = json.load(f)

# ----- Find outfit -----
outfit = next((o for o in data if o["set_id"] == set_id), None)
if not outfit:
    print(f"❌ No outfit found with set_id {set_id}")
    sys.exit(1)

# ----- Load model -----
model = OutfitScoringModel()
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()

# ----- Preprocessing -----
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# ----- Load images -----
images = []
print(f"\n🧥 Items in outfit {set_id}:")
for item in outfit["items"]:
    item_id = item["item_id"]
    image_path = os.path.join(image_dir, item_id + ".jpg")

    if not os.path.exists(image_path):
        print(f"  ⚠️ Missing image: {item_id}")
        continue

    img = Image.open(image_path).convert("RGB")
    img_tensor = transform(img).to(device)
    images.append(img_tensor)
    print(f"  ✅ {item_id}")

if not images:
    print("❌ No images found for the outfit.")
    sys.exit(1)

# ----- Predict score -----
with torch.no_grad():
    score = model(images)
    print(f"\n🎯 Predicted Fashion Compatibility Score: {score.item():.4f}")
