import torch
import torch.nn as nn
from torchvision.models import (
    resnet50, ResNet50_Weights,
    resnet34, ResNet34_Weights,
)
import timm
from typing import Tuple


class LogitsAndEmbeddings(nn.Module):
    """Always returns (logits, embeddings) in forward(x)."""
    def __init__(self):
        super().__init__()

    def forward(self, x) -> Tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError


class ResNetWithEmbeddings(LogitsAndEmbeddings):
    def __init__(self, variant="resnet50", pretrained=True, freeze=True, only_logits=False):
        super().__init__()
        # Build
        if variant == "resnet50":
            weights = ResNet50_Weights.DEFAULT if pretrained else None
            base = resnet50(weights=weights)
        elif variant == "resnet34":
            weights = ResNet34_Weights.DEFAULT if pretrained else None
            base = resnet34(weights=weights)
        else:
            raise ValueError(f"Unsupported ResNet variant: {variant}")

        self.base = base
        self.only_logits = only_logits
        # Expose layers if you like (optional)
        self.conv1   = base.conv1
        self.bn1     = base.bn1
        self.relu    = base.relu
        self.maxpool = base.maxpool
        self.layer1  = base.layer1
        self.layer2  = base.layer2
        self.layer3  = base.layer3
        self.layer4  = base.layer4
        self.avgpool = base.avgpool
        self.fc      = base.fc  # 1000 by default

        if freeze:
            for p in self.parameters():
                p.requires_grad_(False)

    def forward(self, x):
        x = self.conv1(x); x = self.bn1(x); x = self.relu(x); x = self.maxpool(x)
        x = self.layer1(x); x = self.layer2(x); x = self.layer3(x); x = self.layer4(x)
        x = self.avgpool(x)
        feats = torch.flatten(x, 1)                 # embeddings
        logits = self.fc(feats)                     # ImageNet-1k head
        if self.only_logits:
            return logits
        return logits, feats


class TimmWithEmbeddings(LogitsAndEmbeddings):
    """
    Generic wrapper for almost any timm backbone.

    Examples (model_name):
      - ResNet:               "resnet50"
      - DINO (self-supervised):  "vit_small_patch16_224.dino", "vit_base_patch16_224.dino"
    """
    def __init__(
        self,
        model_name: str,
        num_classes: int = 1000,
        pretrained: bool = True,
        freeze: bool = True,
        only_logits: bool = False
    ):
        super().__init__()
        # We set num_classes=0 to get a pure backbone; we'll attach our own head.
        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        feat_dim = getattr(self.backbone, "num_features", None)
        if feat_dim is None:
            raise RuntimeError(f"timm model {model_name} has no 'num_features'.")

        self.head = nn.Linear(feat_dim, num_classes)
        self.feat_dim = feat_dim
        self.only_logits = only_logits
        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad_(False)
            # Usually you’d leave head trainable even if backbone is frozen.
    
    def forward(self, x):
        # timm convention:
        # features = model.forward_features(x)
        # embeddings (pre-logits) = model.forward_head(features, pre_logits=True)
        f = self.backbone.forward_features(x)
        feats = self.backbone.forward_head(f, pre_logits=True)  # pooled penultimate representation
        logits = self.head(feats)
        if self.only_logits:
            return logits
        return logits, feats

    def get_reshape_transform(self):
        """
        Return reshape_transform for ViTs; None for CNNs.
        Maps tokens [B,N,C] -> [B,C,H,W] using timm grid size.
        """
        bb = self.backbone
        is_vit = hasattr(bb, "blocks") and hasattr(bb, "patch_embed")
        if not is_vit:
            return None

        # Determine H, W
        H = W = None
        if hasattr(bb.patch_embed, "grid_size"):
            gs = bb.patch_embed.grid_size
            if isinstance(gs, (tuple, list)) and len(gs) == 2:
                H, W = int(gs[0]), int(gs[1])
        if (H is None or W is None) and hasattr(bb.patch_embed, "patch_size"):
            ps = bb.patch_embed.patch_size
            if isinstance(ps, (tuple, list)):
                ps = ps[0]
            H = W = 224 // int(ps)
        if H is None or W is None:
            H = W = 14  # safe default for 224/16

        def _reshape(t):
            # Expect [B, N, C] tokens; drop CLS at 0
            if t.dim() == 3:
                t = t[:, 1:, :].reshape(t.size(0), H, W, t.size(2))
                return t.permute(0, 3, 1, 2).contiguous()  # [B,C,H,W]
            if t.dim() == 4:  # already BCHW (rare)
                return t
            raise ValueError(f"Unexpected ViT hook tensor shape: {tuple(t.shape)}")
        return _reshape


def build_logits_embedder(
    arch: str,
    *,
    pretrained: bool = True,
    freeze: bool = True,
    num_classes: int = 1000,
    only_logits: bool = False
) -> LogitsAndEmbeddings:
    """
    arch options:
      - "resnet50", "resnet34"
      - "vgg16", "vgg19"
      - Any valid timm name, e.g.:
          "vit_base_patch16_224", "vit_small_patch16_224.dino",
          "vit_base_patch14_dinov2.lvd142m", "convnext_base",
          "swin_base_patch4_window7_224", "tf_efficientnet_b3_ns",
          "mobilenetv3_large_100", "regnety_016", "resnet50"
    """
    arch_l = arch.lower()

    if arch_l in {"resnet50", "resnet34"}:
        return ResNetWithEmbeddings(variant=arch_l, pretrained=pretrained, freeze=freeze, only_logits=only_logits)


    # Otherwise assume a timm model name
    return TimmWithEmbeddings(arch, num_classes=num_classes, pretrained=pretrained, freeze=freeze, only_logits=only_logits)

