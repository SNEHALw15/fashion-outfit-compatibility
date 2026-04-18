import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset import PolyvoreDataset
from models import OutfitScoringModel
from tqdm import tqdm
 
# ⚙️ Configuration
BATCH_SIZE = 1  # set-level training — one outfit per batch
EPOCHS = 8
LEARNING_RATE = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("🔥 Using device:", DEVICE)


# 📦 Paths
JSON_PATH = "C:/Users/dream/fashion-outfit-composer/train_with_negatives.json"
IMAGE_DIR = "C:/Users/dream/Datasets/polyvore_kaggle/polyvore_outfits/images"

# 📊 Dataset + DataLoader
dataset = PolyvoreDataset(json_path=JSON_PATH, image_dir=IMAGE_DIR)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# 🧠 Model, Loss, Optimizer
model = OutfitScoringModel().to(DEVICE)
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
 
# 🔁 Training Loop
for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    loop = tqdm(dataloader, desc=f"Epoch {epoch+1}/{EPOCHS}", leave=False)

    for images, label in loop:
        # Move to device
        images = [img.to(DEVICE) for img in images[0]]  # batch size is 1
        label = label.float().to(DEVICE).view(-1)

        # Forward
        output = model(images)

        # Loss
        loss = criterion(output, label)

        # Backprop
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        loop.set_postfix(loss=loss.item())

    print(f"✅ Epoch {epoch+1}/{EPOCHS} | Avg Loss: {running_loss / len(dataloader):.4f}")

# 💾 Save model
torch.save(model.state_dict(), "model.pt")
print("✅ Training complete. Model saved as model.pt")
