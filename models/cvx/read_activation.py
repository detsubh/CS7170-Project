import torch

data = torch.load(
    "features/layer_10.pt",
    map_location="cpu",
    weights_only=True,
)

activation = data["activation"]

print("Layer:", data["layer_id"])
print("Timestep:", data["timestep"])
print("Video:", data["video_path"])
print("Prompt:", repr(data["prompt"]))
print("Shape:", data["shape"], "dtype:", data["dtype"])
print("Token grid (frames, rows, cols):", data["token_grid"])

# (batch, tokens, dim) -> (batch, latent_frames, rows, cols, dim)
grid = activation.unflatten(1, data["token_grid"])
print("Grid shape:", tuple(grid.shape))
