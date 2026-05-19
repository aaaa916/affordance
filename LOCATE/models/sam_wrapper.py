"""
SAM Feature Extractor Wrapper for LOCATE.

Extracts multi-level features from a frozen SAM ViT-B image encoder
by registering forward hooks on the 4 Global Attention Blocks
(layers 2, 5, 8, 11).

Usage:
    extractor = SAMFeatureExtractor(ckpt_path="checkpoint/sam_vit_b_0196.pth")
    with torch.no_grad():
        features = extractor(ego_image)  # list of 4 x [B, 768, 64, 64]
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
import os

# Add segment-anything to path (assuming sibling directory)
_sys_path_added = False


def _ensure_sam_in_path():
    """Add segment-anything package to sys.path if not already present."""
    global _sys_path_added
    if _sys_path_added:
        return
    # Try common locations relative to this file
    this_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(this_dir, "..", "segment-anything"),
        os.path.join(this_dir, "..", "..", "segment-anything"),
    ]
    for cand in candidates:
        cand = os.path.abspath(cand)
        if os.path.isdir(cand) and cand not in sys.path:
            sys.path.insert(0, cand)
    _sys_path_added = True


_ensure_sam_in_path()

from segment_anything import sam_model_registry  # noqa: E402


class SAMFeatureExtractor(nn.Module):
    """
    Frozen SAM ViT-B feature extractor that intercepts intermediate
    transformer block outputs via forward hooks.

    SAM ViT-B config:
        - embed_dim: 768
        - depth: 12
        - global_attn_indexes: [2, 5, 8, 11]
        - image_size: 1024, patch_size: 16 -> 64x64 feature map
    """

    # Layers to intercept -- these are the global attention blocks
    INTERCEPT_LAYERS = [2, 5, 8, 11]

    # SAM's pixel normalization constants
    SAM_PIXEL_MEAN = [123.675, 116.280, 103.530]
    SAM_PIXEL_STD = [58.395, 57.120, 57.375]

    def __init__(
        self,
        sam_ckpt_path: str = "checkpoint/sam_vit_b_0196.pth",
        target_size: int = 1024,
    ):
        super().__init__()
        self.target_size = target_size
        self.intercept_features: list = []

        # Build SAM ViT-B and grab the image encoder
        sam = sam_model_registry["vit_b"](checkpoint=sam_ckpt_path)
        self.encoder = sam.image_encoder  # ImageEncoderViT

        # Register forward hooks on global attention blocks
        for idx in self.INTERCEPT_LAYERS:
            self.encoder.blocks[idx].register_forward_hook(
                self._make_hook(idx)
            )

        # Freeze all SAM parameters
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.encoder.eval()

        # Register SAM normalization constants as buffers (not parameters)
        self.register_buffer(
            "sam_mean",
            torch.tensor(self.SAM_PIXEL_MEAN).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "sam_std",
            torch.tensor(self.SAM_PIXEL_STD).view(1, 3, 1, 1),
            persistent=False,
        )

    def _make_hook(self, idx: int):
        """Create a forward hook that captures block output."""

        def hook(module: nn.Module, input: torch.Tensor, output: torch.Tensor):
            # SAM Block output: [B, H, W, C] = [B, 64, 64, 768] (NHWC)
            self.intercept_features.append(output)

        return hook

    def _convert_to_sam_norm(self, x: torch.Tensor) -> torch.Tensor:
        """
        Convert ImageNet-normalized input [0,1] range to SAM's normalization.

        The input x arrives ImageNet-normalized:
            x_imagenet = (x_raw - imagenet_mean) / imagenet_std

        We need to recover the [0,1] raw pixel values and then apply
        SAM's normalization.

        ImageNet: mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        SAM:      mean=[123.675, 116.280, 103.530], std=[58.395, 57.120, 57.375]

        Note: SAM expects values in [0, 255] range before normalization.
        """
        imagenet_mean = torch.tensor(
            [0.485, 0.456, 0.406], device=x.device, dtype=x.dtype
        ).view(1, 3, 1, 1)
        imagenet_std = torch.tensor(
            [0.229, 0.224, 0.225], device=x.device, dtype=x.dtype
        ).view(1, 3, 1, 1)

        # Recover [0,1] range from ImageNet normalization
        x_raw = x * imagenet_std + imagenet_mean  # now in [0, 1]

        # Scale to [0, 255]
        x_255 = x_raw * 255.0

        # Apply SAM normalization
        x_sam = (x_255 - self.sam_mean) / self.sam_std
        return x_sam

    def forward(self, x: torch.Tensor) -> list:
        """
        Extract multi-level SAM features from an ego-centric image.

        Args:
            x: ImageNet-normalized image tensor [B, 3, 224, 224]

        Returns:
            List of 4 feature tensors, each [B, 768, 64, 64] (NCHW),
            corresponding to SAM blocks [2, 5, 8, 11].
        """
        self.intercept_features.clear()

        # Convert from ImageNet norm to SAM norm
        x_sam = self._convert_to_sam_norm(x)

        # Upsample to SAM's native 1024x1024 resolution
        # This is REQUIRED because SAM's pos_embed is fixed at 64x64
        x_1024 = F.interpolate(
            x_sam,
            size=(self.target_size, self.target_size),
            mode="bilinear",
            align_corners=False,
        )

        # Forward through SAM encoder (triggers hooks)
        _ = self.encoder(x_1024)

        # Convert captured features from NHWC [B, 64, 64, 768] to NCHW [B, 768, 64, 64]
        features = []
        for feat in self.intercept_features:
            features.append(feat.permute(0, 3, 1, 2).contiguous())

        return features
