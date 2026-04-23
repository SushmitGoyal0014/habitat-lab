import torch
import torch.nn as nn
from torchvision import models

# 🔹 Visual Encoder
class VisualEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        resnet = models.resnet18(pretrained=True)
        self.encoder = nn.Sequential(*list(resnet.children())[:-1])

    def forward(self, x):
        x = self.encoder(x)
        return x.view(x.size(0), -1)

# 🔹 Text Encoder
class TextEncoder(nn.Module):
    def __init__(self, vocab_size=1000, embed_dim=128, hidden_dim=256):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)

    def forward(self, x):
        x = self.embedding(x)
        _, (h, _) = self.lstm(x)
        return h.squeeze(0)

# 🔹 Fusion Module
class FusionModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(512 + 256, 256)

    def forward(self, v, t):
        x = torch.cat([v, t], dim=1)
        return self.fc(x)

# 🔹 Policy Head
class PolicyHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(256, 4)

    def forward(self, x):
        return self.fc(x)

# 🔹 Full Model
class VLNModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = VisualEncoder()
        self.text = TextEncoder()
        self.fusion = FusionModule()
        self.policy = PolicyHead()

    def forward(self, image, instruction):
        v = self.visual(image)
        t = self.text(instruction)
        f = self.fusion(v, t)
        return self.policy(f)
