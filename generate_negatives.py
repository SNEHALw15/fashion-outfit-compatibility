import json
import random

# ✅ Load your train.json file
with open("C:/Users/dream/Datasets/polyvore_kaggle/polyvore_outfits/disjoint/train.json", "r") as f:
    train_data = json.load(f)

# ✅ Extract all unique item_ids
all_items = list({item["item_id"] for outfit in train_data for item in outfit["items"]})

# ✅ Build positive samples
positive_data = [
    {
        "items": [item["item_id"] for item in outfit["items"]],
        "label": 1
    }
    for outfit in train_data
]

# ✅ Build negative samples (with no duplicate of positives)
positive_sets = [tuple(p["items"]) for p in positive_data]
negative_data = []

for pos in positive_data:
    num_items = len(pos["items"])
    while True:
        negative_items = random.sample(all_items, num_items)
        if tuple(negative_items) not in positive_sets:
            break
    negative_data.append({"items": negative_items, "label": 0})

# ✅ Combine and save
combined = positive_data + negative_data
random.shuffle(combined)

output_path = "C:/Users/dream/fashion-outfit-composer/train_with_negatives.json"
with open(output_path, "w") as f:
    json.dump(combined, f, indent=2)

print("✅ Done. Saved:", output_path)
print("Total samples:", len(combined))
