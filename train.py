import hydra
from omegaconf import DictConfig
import lightning as L
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# 1. Define the PyTorch Lightning System using Hydra configs
class HydraWeatherModel(L.LightningModule):
    def __init__(self, model_cfg: DictConfig, data_cfg: DictConfig):
        super().__init__()
        self.save_hyperparameters() # Saves config mapping for reproducibility
        self.model_cfg = model_cfg
        
        # Use config values instead of hardcoded numbers
        self.linear = nn.Linear(data_cfg.num_features, model_cfg.hidden_dim)
        self.criterion = nn.MSELoss()

    def forward(self, x):
        return self.linear(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        predictions = self(x)
        loss = self.criterion(predictions, y)
        self.log("train_loss", loss)
        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.model_cfg.lr)


# 2. The Main Entry Point managed by Hydra
@hydra.main(version_base=None, config_path="config", config_name="config")
def train(cfg: DictConfig):
    # Print the loaded configuration so we can verify it
    print("-" * 40)
    print("LOADED CONFIGURATION:")
    print(f"Data features: {cfg.data.num_features}")
    print(f"Learning Rate: {cfg.model.lr}")
    print(f"Max Epochs:    {cfg.epochs}")
    print("-" * 40)

    # Generate mock weather data using config specs
    X = torch.randn(1000, cfg.data.num_features)
    Y = X * 0.8 + 0.1
    dataloader = DataLoader(TensorDataset(X, Y), batch_size=cfg.data.batch_size)

    # Initialize model and trainer using config settings
    model = HydraWeatherModel(model_cfg=cfg.model, data_cfg=cfg.data)
    
    trainer = L.Trainer(
        max_epochs=cfg.epochs,
        accelerator=cfg.accelerator,
        devices="auto"
    )

    # Start training
    trainer.fit(model, dataloader)

if __name__ == "__main__":
    train()

