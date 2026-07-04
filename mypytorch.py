import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# 1. Create Mock Weather Data (1000 days of [Temperature, Humidity])
# Input (X) is today's weather, Target (Y) is tomorrow's weather
X = torch.randn(1000, 2) 
Y = X * 0.8 + 0.1  # Simulate some basic relationship

dataset = TensorDataset(X, Y)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

# 2. Define a Simple PyTorch Model
class SimpleWeatherModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 2) # 2 inputs in, 2 outputs out

    def forward(self, x):
        return self.linear(x)

# 3. Manual Training Loop
model = SimpleWeatherModel().to("cuda" if torch.cuda.is_available() else "cpu")
optimizer = optim.Adam(model.parameters(), lr=0.01)
criterion = nn.MSELoss()

for epoch in range(5):  # Train for 5 epochs
    for batch_x, batch_y in dataloader:
        # Move data to GPU manually
        batch_x = batch_x.to(model.linear.weight.device)
        batch_y = batch_y.to(model.linear.weight.device)
        
        # Forward pass
        predictions = model(batch_x)
        loss = criterion(predictions, batch_y)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
    print(f"Epoch {epoch} complete. Loss: {loss.item():.4f}")

