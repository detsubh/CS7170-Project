import torch

data = torch.load(
    "features/layer_10.pt",
    map_location="cpu",
    weights_only=True,
)

print("Layer:", data["layer_id"])
print("Number of records:", data["num_records"])

for record in data["records"]:
    activation = record["activation"]

    print(
        "Invocation:",
        record["invocation"],
        "shape:",
        record["shape"],
        "dtype:",
        record["dtype"],
    )