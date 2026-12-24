from __future__ import annotations

import copy
import math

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


def _get_encoder(backbone: nn.Module) -> nn.Module | None:
    return getattr(backbone, "encoder", None)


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


class SinusoidalPositionalEncoding(nn.Module):
    """Parameter-free sinusoidal positional encoding for simplified DeBERTa predictor.

    DeBERTa-v3 embeddings contain NO absolute positional embeddings (position is handled
    via disentangled relative attention inside DeBERTa layers). Without this, feeding
    DeBERTa embeddings into vanilla nn.TransformerEncoder produces a permutation-invariant
    bag-of-tokens model.
    """

    def __init__(self, d_model: int, max_len: int = 4096) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        if seq_len > self.pe.size(1):
            raise ValueError(f"Sequence length {seq_len} exceeds sinusoidal max_len={self.pe.size(1)}.")
        return x + self.pe[:, :seq_len].to(dtype=x.dtype, device=x.device)


class TargetNetwork(nn.Module):
    """Frozen first-L layers of the Reward Model (Caution target)."""

    def __init__(
        self,
        rm_model: nn.Module,
        num_layers: int = 10,
        pooling: str = "mean",
        truncate_layers: bool = True,
    ) -> None:
        super().__init__()
        if pooling not in ("mean", "cls"):
            raise ValueError(f"Unknown pooling mode: {pooling}")
        self.num_layers = num_layers
        self.pooling = pooling
        self.truncated = False
        self.rm_copy = copy.deepcopy(rm_model)
        if truncate_layers:
            backbone = _get_backbone(self.rm_copy)
            enc = _get_encoder(backbone)
            if enc is not None and hasattr(enc, "layer") and hasattr(enc, "get_attention_mask"):
                # Exact truncation: DeBERTa applies LayerNorm inside each layer (post-LN),
                # so encoder output after layer[:L] equals hidden_states[L] exactly.
                enc.layer = nn.ModuleList(list(enc.layer)[: min(num_layers, len(enc.layer))])
                self.truncated_backbone = backbone
                self.truncated = True
        for p in self.rm_copy.parameters():
            p.requires_grad = False
        self.rm_copy.eval()

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.truncated:
            out = self.truncated_backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=False,
            )
            h_l = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        else:
            out = self.rm_copy(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
            )
            h_l = out.hidden_states[self.num_layers]
        if self.pooling == "cls":
            return h_l[:, 0, :]
        mask = attention_mask.unsqueeze(-1).to(h_l.dtype)
        return (h_l * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)


class PredictorNetwork(nn.Module):
    """Offline predictor matching frozen RM layer-L features."""

    def __init__(
        self,
        rm_model: nn.Module,
        num_layers: int = 10,
        arch: str = "simplified",
        embedding: str = "shared_trainable",
        use_projection: bool = True,
        max_pos_len: int = 4096,
        pooling: str = "mean",
        use_pos_enc: bool = True,
    ) -> None:
        super().__init__()
        if pooling not in ("mean", "cls"):
            raise ValueError(f"Unknown pooling mode: {pooling}")
        self.pooling = pooling
        self.use_pos_enc = use_pos_enc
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
        self.pos_enc: SinusoidalPositionalEncoding | None = None
        self.encoder_full: nn.Module | None = None

        if arch == "simplified":
            self.pos_enc = (
                SinusoidalPositionalEncoding(hidden_size, max_len=max_pos_len)
                if use_pos_enc
                else None
            )
            layer = nn.TransformerEncoderLayer(
                d_model=hidden_size,
                nhead=num_heads,
                dim_feedforward=hidden_size * 4,
                activation="gelu",
                batch_first=True,
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        elif arch == "full":
            src_enc = _get_encoder(backbone)
            if src_enc is not None and hasattr(src_enc, "layer") and hasattr(src_enc, "get_attention_mask"):
                # Copy exact DeBERTa encoder (preserves relative positional embeddings + mask helpers)
                # truncated to the first num_layers layers, then randomly re-initialize.
                enc_copy = copy.deepcopy(src_enc)
                enc_copy.layer = nn.ModuleList(list(enc_copy.layer)[: min(num_layers, len(enc_copy.layer))])
                enc_copy.apply(_init_weights)
                self.encoder_full = enc_copy
            else:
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
            if self.pos_enc is not None:
                x = self.pos_enc(x)
            h = self.encoder(x, src_key_padding_mask=(attention_mask == 0))
        elif self.encoder_full is not None:
            enc_out = self.encoder_full(x, attention_mask, output_hidden_states=False)
            h = enc_out.last_hidden_state if hasattr(enc_out, "last_hidden_state") else enc_out[0]
        else:
            h = x
            for layer in self.layers:
                out = layer(h, attention_mask=attention_mask)
                h = out[0] if isinstance(out, tuple) else out
        if self.pooling == "cls":
            pooled = h[:, 0, :]
        else:
            mask = attention_mask.unsqueeze(-1).to(h.dtype)
            pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.projection(pooled)
