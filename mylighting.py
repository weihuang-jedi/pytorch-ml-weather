import lightning as L
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# 1. Define the System (Model + Optimization Logic)
class LightningWeatherModel(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 2)  # Pure PyTorch Layer
        self.criterion = nn.MSELoss()  # Pure PyTorch Loss

    def forward(self, x):
        return self.linear(x)

    # Lightning automatically handles the loop, gradients, and device placement
    def training_step(self, batch, batch_idx):
        x, y = batch
        predictions = self(x)
        loss = self.criterion(predictions, y)
        
        # Automatically logs to TensorBoard
        self.log("train_loss", loss) 
        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=0.01)

# 2. Prepare Data
X = torch.randn(1000, 2)
Y = X * 0.8 + 0.1
dataloader = DataLoader(TensorDataset(X, Y), batch_size=32)

# 3. Train Scalably using the Trainer
model = LightningWeatherModel()

# The Trainer abstracts away hardware. 
trainer = L.Trainer(
    max_epochs=5,
    accelerator="auto",       # Automatically finds CPU, GPU, or Apple Silicon
    devices="auto",           # Uses all available GPUs
    precision="16-mixed"      # Toggles Mixed Precision training to save GPU VRAM
)

trainer.fit(model, dataloader)

