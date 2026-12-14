"""Backbone builders for CNN, Vision Transformer, and State-Space Mamba models."""

import copy
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

from .adapters import adapt_conv_in_channels
from .exact_ss2d import ExactSS2DMixer


@dataclass
class ModelOutput:
    """Lightweight classification output container."""

    logits: torch.Tensor
    loss: Optional[torch.Tensor] = None
    hidden_states: Optional[torch.Tensor] = None


@dataclass
class MuellerMambaClassifierConfig:
    """Configuration for the 4-directional 2D selective SSM classifier."""

    model_type: str = "mueller_mamba_classifier"
    in_channels: int = 3
    num_classes: int = 2
    stage_dims: Tuple[int, ...] = (32, 64, 128, 256)
    dropout: float = 0.2
    ckpt: bool = False


class MuellerMambaClassifier(nn.Module):
    """
    Mueller Matrix State-Space Architecture (VisionMamba-SS2D).
    Employs 4-directional selective state-space scans (SS2D) across spatial polarimetric features.
    """

    def __init__(self, config: Optional[MuellerMambaClassifierConfig] = None, **kwargs):
        super().__init__()
        if config is None:
            config = MuellerMambaClassifierConfig(**kwargs)
        self.config: MuellerMambaClassifierConfig = config

        dims = list(config.stage_dims)
        self.stem = nn.Sequential(
            nn.Conv2d(config.in_channels, dims[0], kernel_size=4, stride=4),
            nn.GroupNorm(1, dims[0]),
            nn.SiLU(),
        )
        self.stage1 = nn.Sequential(
            ExactSS2DMixer(dims[0], ckpt=config.ckpt),
            ExactSS2DMixer(dims[0], ckpt=config.ckpt),
        )
        self.down1 = nn.Sequential(
            nn.Conv2d(dims[0], dims[1], kernel_size=2, stride=2),
            nn.GroupNorm(1, dims[1]),
        )
        self.stage2 = nn.Sequential(
            ExactSS2DMixer(dims[1], ckpt=config.ckpt),
            ExactSS2DMixer(dims[1], ckpt=config.ckpt),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(dims[1], dims[2], kernel_size=2, stride=2),
            nn.GroupNorm(1, dims[2]),
        )
        self.stage3 = nn.Sequential(
            ExactSS2DMixer(dims[2], ckpt=config.ckpt),
            ExactSS2DMixer(dims[2], ckpt=config.ckpt),
        )
        self.down3 = nn.Sequential(
            nn.Conv2d(dims[2], dims[3], kernel_size=2, stride=2),
            nn.GroupNorm(1, dims[3]),
        )
        self.stage4 = nn.Sequential(
            ExactSS2DMixer(dims[3], ckpt=config.ckpt),
            ExactSS2DMixer(dims[3], ckpt=config.ckpt),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(config.dropout),
            nn.Linear(dims[3], config.num_classes),
        )

    def forward(
        self,
        x: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        return_dict: bool = True,
        **kwargs,
    ) -> Union[ModelOutput, Tuple[torch.Tensor, ...]]:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.down1(x)
        x = self.stage2(x)
        x = self.down2(x)
        x = self.stage3(x)
        x = self.down3(x)
        feats = self.stage4(x)
        pooled = self.pool(feats).flatten(1)
        logits = self.classifier(pooled)

        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits, labels)

        if not return_dict:
            return (logits, loss) if loss is not None else (logits,)

        return ModelOutput(logits=logits, loss=loss, hidden_states=feats)


class PretrainedModelCache:
    """Loads initial 3-channel ImageNet backbone weights once into CPU memory."""

    def __init__(self, model_names: Optional[Tuple[str, ...]] = None):
        if model_names is None:
            model_names = ("DenseNet-121", "Swin-T", "DeiT-T", "MambaOut-T")
        self.state_dicts: Dict[str, dict] = {}
        print("Caching pretrained ImageNet backbones once into CPU RAM...", flush=True)

        if "DenseNet-121" in model_names:
            m_dn = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
            self.state_dicts["DenseNet-121"] = copy.deepcopy(m_dn.state_dict())

        timm_map = {
            "Swin-T": "swin_tiny_patch4_window7_224",
            "DeiT-T": "deit_tiny_patch16_224",
            "MambaOut-T": "mambaout_tiny",
        }
        for model_key in model_names:
            if model_key in timm_map:
                m = timm.create_model(
                    timm_map[model_key],
                    pretrained=True,
                    in_chans=3,
                    num_classes=2,
                    drop_rate=0.2,
                )
                self.state_dicts[model_key] = copy.deepcopy(m.state_dict())

    def build_model(
        self,
        model_name: str,
        eff_channels: int,
        num_classes: int = 2,
        pretrained: bool = True,
    ) -> nn.Module:
        return build_backbone(
            model_name=model_name,
            pretrained=pretrained,
            eff_channels=eff_channels,
            pretrained_cache=self.state_dicts,
            num_classes=num_classes,
        )


def build_backbone(
    model_name: str,
    pretrained: bool,
    eff_channels: int,
    pretrained_cache: Optional[Dict[str, dict]] = None,
    num_classes: int = 2,
) -> nn.Module:
    """Instantiate any supported polarimetric benchmark backbone."""
    if model_name == "DenseNet-121":
        if pretrained and pretrained_cache is not None and "DenseNet-121" in pretrained_cache:
            model = models.densenet121(weights=None)
            model.load_state_dict(pretrained_cache["DenseNet-121"])
        elif pretrained:
            model = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
        else:
            model = models.densenet121(weights=None)
        in_features = model.classifier.in_features
        model.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(in_features, num_classes),
        )
        if eff_channels != 3:
            model.features.conv0 = adapt_conv_in_channels(
                model.features.conv0, eff_channels, preserve_variance=True
            )
        return model

    if model_name in ("Swin-T", "DeiT-T", "MambaOut-T"):
        timm_map = {
            "Swin-T": "swin_tiny_patch4_window7_224",
            "DeiT-T": "deit_tiny_patch16_224",
            "MambaOut-T": "mambaout_tiny",
        }
        use_cache = pretrained and pretrained_cache is not None and model_name in pretrained_cache
        model = timm.create_model(
            timm_map[model_name],
            pretrained=(pretrained and not use_cache),
            in_chans=3,
            num_classes=num_classes,
            drop_rate=0.2,
        )
        if use_cache:
            model.load_state_dict(pretrained_cache[model_name])
            model.reset_classifier(num_classes)
        if eff_channels != 3:
            if model_name in ("Swin-T", "DeiT-T"):
                model.patch_embed.proj = adapt_conv_in_channels(
                    model.patch_embed.proj, eff_channels, preserve_variance=True
                )
            else:
                model.stem.conv1 = adapt_conv_in_channels(
                    model.stem.conv1, eff_channels, preserve_variance=True
                )
        return model

    if model_name == "VisionMamba-SS2D":
        cfg = MuellerMambaClassifierConfig(
            in_channels=eff_channels,
            num_classes=num_classes,
            stage_dims=(32, 64, 128, 256),
            dropout=0.2,
            ckpt=False,
        )
        return MuellerMambaClassifier(cfg)

    raise ValueError(f"Unsupported model_name: {model_name}")
