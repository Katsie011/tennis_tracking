import torch
from ..TRACE.BallTrackNet import BallTrackerNet

# 1. Instantiate and load your model
# model = BallTrackerNet(out_channels=2)
# model.load_state_dict(
#     torch.load("TRACE/TrackNet/Weights.pth", map_location="cpu")["model_state"]
# )
# model.eval()

model = BallTrackerNet(out_channels=2)
model.load_state_dict(
    torch.load("TRACE/TrackNet/Weights.pth", map_location="cpu", weights_only=False)[
        "model_state"
    ]
)
model.eval()

# 2. Create a dummy input tensor
dummy_input = torch.randn(1, 9, 360, 640)

# 3. Use torch.jit.trace to create a ScriptModule
traced_model = torch.jit.trace(model, dummy_input)

# 4. Save the traced model
traced_model.save("../TrackNet/Weights_traced_model.pt")
