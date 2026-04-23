import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn as nn
import torch.optim as optim
from models.vln_model import VLNModel

# Dummy dataset
def generate_dummy_data(batch_size=8):
    images = torch.randn(batch_size, 3, 224, 224)
    instructions = torch.randint(0, 1000, (batch_size, 10))
    actions = torch.randint(0, 4, (batch_size,))
    return images, instructions, actions

# Model
model = VLNModel()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# Training + Validation
for epoch in range(5):
    # 🔹 Training
    model.train()
    images, instructions, actions = generate_dummy_data()

    outputs = model(images, instructions)
    loss = criterion(outputs, actions)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # 🔹 Validation
    model.eval()
    with torch.no_grad():
        val_images, val_instructions, val_actions = generate_dummy_data()
        val_outputs = model(val_images, val_instructions)
        val_loss = criterion(val_outputs, val_actions)

    print(f"Epoch {epoch}, Train Loss: {loss.item()}, Val Loss: {val_loss.item()}")

# Save model
torch.save(model.state_dict(), "vln_model.pth")
print("Model saved!")
