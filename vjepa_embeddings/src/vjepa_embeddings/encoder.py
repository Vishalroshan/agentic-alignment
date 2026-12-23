"""V-JEPA 2.1 encoder adapter. Load only a trusted local slim checkpoint."""
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F
from .constants import IMG

class Encoder:
    def __init__(self, repo, checkpoint, device="cuda", precision="bf16"):
        self.device = torch.device(device)
        self.precision = precision
        if self.device.type != "cuda" and precision == "bf16":
            raise ValueError("Use --precision fp32 for CPU")
        if self.device.type == "cuda" and precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise ValueError("BF16 unsupported; fp32 is an explicit non-legacy option")
        repo = Path(repo).resolve()
        if not (repo / "app" / "vjepa_2_1" / "models" / "vision_transformer.py").is_file():
            raise FileNotFoundError(f"Expected V-JEPA source checkout: {repo}")
        sys.path.insert(0, str(repo))
        from app.vjepa_2_1.models.vision_transformer import vit_large
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.model = vit_large(**ck["kwargs"])
        self.model.load_state_dict(ck["state_dict"], strict=True)
        del ck
        self.model = self.model.to(self.device).eval()
        if self.model.out_layers is not None or self.model.return_hierarchical:
            raise ValueError("Expected plain patch-token output")
        self.mean = torch.tensor([.485,.456,.406], device=self.device).view(1,3,1,1,1)
        self.std = torch.tensor([.229,.224,.225], device=self.device).view(1,3,1,1,1)

    def preprocess(self, frames):
        # Resize in small groups to bound native-resolution GPU float buffers.
        # No temporal operation occurs here; the encoder still sees all 64 frames.
        groups = []
        for start in range(0,len(frames),16):
            x = torch.from_numpy(np.ascontiguousarray(frames[start:start+16])).to(self.device)
            x = x.permute(3,0,1,2).float().div_(255.)
            x = F.interpolate(x.permute(1,0,2,3), size=(IMG,IMG),
                              mode="bilinear", align_corners=False,
                              antialias=True).permute(1,0,2,3)[None]
            groups.append((x-self.mean)/self.std)
        return torch.cat(groups,dim=2)

    @torch.inference_mode()
    def __call__(self, frames, keep):
        x = self.preprocess(frames)
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16,
                            enabled=self.precision=="bf16"):
            z = self.model(x, masks=[keep[None]], training=False)
        return z[0].float()
