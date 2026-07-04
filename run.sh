#!/bin/bash
set -x

# Now that your script is dynamic, you can run experiments entirely from your command line without touching your Python code. This is exactly how ECMWF engineers train models via Anemoi:

# Run the default setup:

python train.py

# Override the learning rate and epochs on the fly:

# python train.py model.lr=0.005 epochs=10

# Swap out the whole model architecture:

# If you write a new configuration file called config/model/gnn.yaml, you can tell Hydra to swap it in immediately:

# python train.py model=gnn

# In Anemoi, instead of swapping linear.yaml for gnn.yaml, you are swapping a small toy graph configuration for the full, complex AIFS icosahedral grid processor config.

# Now that you have seen Hydra, PyTorch, and PyTorch Lightning working together in a basic sandbox, we are ready to look at how Anemoi specifically manages weather datasets. Would you like to see how Anemoi's Data Recipes structure physical weather variables like ERA5 data into this workflow?

