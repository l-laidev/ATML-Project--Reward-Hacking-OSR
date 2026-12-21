from __future__ import annotations

import copy

import torch
import torch.nn as nn


def _get_backbone(rm_model: nn.Module) -> nn.Module:
    for attr in ("deberta", "model", "transformer"):
        if hasattr(rm_model, attr):
            return getattr(rm_model, attr)
    return rm_model


def _get_embeddings(backbone: nn.Module) -> nn.Module:
    if hasattr(backbone, "embeddings"):
        return backbone.embeddings
    if hasattr(backbone, "embed_tokens"):
        return backbone.embed_tokens
    raise ValueError("Unsupported backbone: cannot locate embeddings.")


def _get_encoder_layers(backbone: nn.Module) -> nn.ModuleList:
    if hasattr(backbone, "encoder") and hasattr(backbone.encoder, "layer"):
        return backbone.encoder.layer
    if hasattr(backbone, "layers"):
        return backbone.layers
    raise ValueError("Unsupported backbone: cannot locate transformer layers.")


def _init_weights(module: nn.Module) -> None:
    if isinstance(module, (nn.Linear, nn.Embedding)):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.LayerNorm):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


class TargetNetwork(nn.Module):
    """Frozen first-L layers of the Reward Model (Caution target)."""

    def __init__(self, rm_model: nn.Module, num_layers: int = 10) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.rm_copy = copy.deepcopy(rm_model)
        for p in self.rm_copy.parameters():
            p.requires_grad = False
        self.rm_copy.eval()

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.rm_copy(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        h_l = out.hidden_states[self.num_layers]
        mask = attention_mask.unsqueeze(-1).to(h_l.dtype)
        return (h_l * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)


class PredictorNetwork(nn.Module):
    """Lightweight offline predictor matching frozen RM layer-L features."""

    def __init__(
        self,
        rm_model: nn.Module,
        num_layers: int = 10,
        arch: str = "simplified",
        embedding: str = "shared_trainable",
        use_projection: bool = True,
    ) -> None:
        super().__init__()
        cfg = rm_model.config
        hidden_size = cfg.hidden_size
        num_heads = getattr(cfg, "num_attention_heads", 8)
        backbone = _get_backbone(rm_model)
        src_emb = _get_embeddings(backbone)

        self.embeddings = copy.deepcopy(src_emb)
        if embedding == "shared_frozen":
            for p in self.embeddings.parameters():
                p.requires_grad = False
        elif embedding == "separate":
            self.embeddings.apply(_init_weights)
        elif embedding != "shared_trainable":
            raise ValueError(f"Unknown embedding strategy: {embedding}")

        self.arch = arch
        if arch == "simplified":
            layer = nn.TransformerEncoderLayer(
                d_model=hidden_size,
                nhead=num_heads,
                dim_feedforward=hidden_size * 4,
                activation="gelu",
                batch_first=True,
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        elif arch == "full":
            src_layers = _get_encoder_layers(backbone)
            self.layers = nn.ModuleList(
                [copy.deepcopy(src_layers[i]) for i in range(min(num_layers, len(src_layers)))]
            )
            self.layers.apply(_init_weights)
        else:
            raise ValueError(f"Unknown predictor arch: {arch}")

        self.projection = nn.Linear(hidden_size, hidden_size) if use_projection else nn.Identity()

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        x = self.embeddings(input_ids)
        if self.arch == "simplified":
            h = self.encoder(x, src_key_padding_mask=(attention_mask == 0))
        else:
            h = x
            for layer in self.layers:
                out = layer(h, attention_mask=None)
                h = out[0] if isinstance(out, tuple) else out
        mask = attention_mask.unsqueeze(-1).to(h.dtype)
        pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.projection(pooled)
