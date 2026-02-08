"""Build full model from a sequence of blocks and the final layer; track used pieces."""

from dataclasses import dataclass, field

import torch
import torch.nn as nn

from rebuild.pieces import (
    IN_DIM,
    build_block_from_pieces,
    load_pieces,
)


@dataclass
class ModelState:
    """
    A partial or complete model: sequence of blocks (each block = (inp_piece_idx, out_piece_idx))
    and the set of piece indices already used (so we never reuse the same piece).
    """

    block_sequence: list[tuple[int, int]] = field(default_factory=list)
    used_inp: set[int] = field(default_factory=set)
    used_out: set[int] = field(default_factory=set)

    def can_add_block(self, inp_idx: int, out_idx: int) -> bool:
        """Return True if this block does not reuse any already-used piece."""
        return inp_idx not in self.used_inp and out_idx not in self.used_out

    def add_block(self, inp_idx: int, out_idx: int) -> "ModelState":
        """Return a new ModelState with this block appended (immutable)."""
        return ModelState(
            block_sequence=self.block_sequence + [(inp_idx, out_idx)],
            used_inp=self.used_inp | {inp_idx},
            used_out=self.used_out | {out_idx},
        )

    def copy(self) -> "ModelState":
        return ModelState(
            block_sequence=list(self.block_sequence),
            used_inp=set(self.used_inp),
            used_out=set(self.used_out),
        )


class FullModel(nn.Module):
    """Full model: optional blocks (each 48->96->48 + residual) then final linear 48->1."""

    def __init__(
        self,
        blocks: list[nn.Module],
        final_linear: nn.Linear,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(blocks)
        self.final = final_linear

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x)
        return self.final(x)


def build_model(
    pieces: dict[int, dict[str, torch.Tensor]],
    state: ModelState,
    final_piece_idx: int,
) -> FullModel:
    """
    Build a FullModel from a ModelState and the final layer piece index.
    """
    blocks = [build_block_from_pieces(pieces, inp_idx, out_idx) for inp_idx, out_idx in state.block_sequence]
    final_state = pieces[final_piece_idx]
    final_linear = nn.Linear(IN_DIM, 1)
    final_linear.load_state_dict(final_state, strict=True)
    return FullModel(blocks=blocks, final_linear=final_linear)


class BatchedModel(nn.Module):
    """Wraps multiple FullModels to run forward in one pass; returns predictions of shape [B, N]."""

    def __init__(self, models: list[FullModel]) -> None:
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, x: torch.Tensor, use_streams: bool = True) -> torch.Tensor:
        # x: [N, 48] -> stack of [N] from each model -> [B, N]
        models = self.models
        if use_streams and x.is_cuda and len(models) > 1:
            # Run each model on its own CUDA stream for parallel execution
            streams = [torch.cuda.Stream() for _ in range(len(models))]
            preds: list[torch.Tensor] = [None] * len(models)  # type: ignore[list-item]
            for i, m in enumerate(models):
                with torch.cuda.stream(streams[i]):
                    p = m(x)
                    preds[i] = p.squeeze(-1) if p.dim() > 1 else p
            torch.cuda.synchronize()
            out = torch.stack(preds, dim=0)
        else:
            preds = [m(x) for m in models]
            out = torch.stack([p.squeeze(-1) if p.dim() > 1 else p for p in preds], dim=0)
        return out  # [B, N]


def batched_mse(pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """pred: [B, N], y: [N]. Returns [B] MSE per model."""
    return ((pred - y.unsqueeze(0)) ** 2).mean(dim=1)
