import torch
import torch.nn as nn
from torchvision.models import efficientnet_b2, EfficientNet_B2_Weights

class OutfitScoringModel(nn.Module):
    def __init__(self, embedding_dim=1000, mlp_hidden_dim=512):
        super(OutfitScoringModel, self).__init__()

        # Load pretrained EfficientNet B2
        backbone = efficientnet_b2(weights=EfficientNet_B2_Weights.IMAGENET1K_V1)
        self.feature_extractor = backbone.features
        self.pooling = nn.AdaptiveAvgPool2d(1)

        # Flattened output is 1408-dim
        self.embedding_dim = 1408

        # Mean pooling layer for set
        self.mean_pool = lambda x: torch.stack(x).mean(dim=0)

        # MLP head
        self.mlp = nn.Sequential(
            nn.Linear(self.embedding_dim, mlp_hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(mlp_hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, item_images):
        embeddings = []
        for image in item_images:
            x = self.feature_extractor(image.unsqueeze(0))  # Add batch dim
            x = self.pooling(x)
            x = x.view(x.size(0), -1)  # Flatten
            embeddings.append(x.squeeze(0))

        set_embedding = self.mean_pool(embeddings)
        score = self.mlp(set_embedding)
        return score
