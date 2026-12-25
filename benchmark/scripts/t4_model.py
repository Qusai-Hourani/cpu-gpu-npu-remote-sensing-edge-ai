"""The HSRS-SC spectral projection and June backbone."""

import sys

sys.dont_write_bytecode = True

import torch
from torch import nn

from t4_common import CLASSES, RGB_BANDS, ROOT

sys.path.insert(0, str(ROOT / "main_scripts"))


class SpectralFront(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.spectral = nn.Conv2d(48, 3, kernel_size=1, bias=False)
        self.backbone = backbone
        with torch.no_grad():
            self.spectral.weight.zero_()
            self.spectral.weight[range(3), list(RGB_BANDS), 0, 0] = 1

    def forward(self, inputs):
        return self.backbone(self.spectral(inputs))

    @torch.no_grad()
    def check_initialization(self, inputs):
        self.eval()
        wanted = self.backbone(inputs[:, list(RGB_BANDS)].contiguous())
        actual = self(inputs)
        largest = (actual - wanted).abs().max().item()
        if not (0.0 <= largest <= 1e-4):
            raise ValueError(f"Initial spectral projection changed backbone logits by {largest}")
        return largest


def load_checkpoint(model_name, checkpoint):
    from export_converged_3datasets_to_onnx import build_model

    model = SpectralFront(build_model(model_name, num_classes=len(CLASSES)))
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    return model.eval()
