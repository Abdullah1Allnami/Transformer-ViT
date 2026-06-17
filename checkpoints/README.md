# Model Checkpoints Folder

Place your trained `vit_model.pth` weight file here.

Both `app.py` (Flask) and `streamlit_app.py` (Streamlit) will automatically detect and load the model weights from this directory.

## File Format Requirements
The checkpoint file should be named `vit_model.pth` and contain a dictionary with the following keys:
- `epoch`: (int) the number of epochs trained
- `model_state_dict`: (dict) PyTorch state dict of the model
- `optimizer_state_dict`: (dict) PyTorch state dict of the optimizer
- `val_acc`: (float) Validation accuracy achieved
- `hyperparameters`: (dict) Dictionary of hyperparams defining the model size:
  - `patch_size`: (int) e.g., 4
  - `embed_dim`: (int) e.g., 64
  - `depth`: (int) e.g., 4
  - `num_heads`: (int) e.g., 4
  - `mlp_dim`: (int) e.g., 128
