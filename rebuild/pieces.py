"""Load piece files and build the set of all candidate blocks (48×48)."""

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

# Expected shapes: PyTorch Linear weight is (out_features, in_features)
# inp: 48 -> 96  => weight (96, 48)
# out: 96 -> 48  => weight (48, 96)
# final: 48 -> 1 => weight (1, 48)
INP_SHAPE = (96, 48)
OUT_SHAPE = (48, 96)
FINAL_SHAPE = (1, 48)

IN_DIM = 48
HIDDEN_DIM = 96


def _get_weight_shape(state: dict[str, torch.Tensor]) -> tuple[int, ...]:
    w = state.get("weight")
    if w is None:
        raise ValueError("Piece has no 'weight' key")
    return tuple(w.shape)


class BlockFromPieces(nn.Module):
    """A residual block built from two piece files: inp (48->96) and out (96->48)."""

    def __init__(self, inp_state: dict[str, torch.Tensor], out_state: dict[str, torch.Tensor]) -> None:
        super().__init__()
        self.inp = nn.Linear(IN_DIM, HIDDEN_DIM)
        self.activation = nn.ReLU()
        self.out = nn.Linear(HIDDEN_DIM, IN_DIM)
        # Load weights: PyTorch Linear expects weight (out, in)
        self.inp.load_state_dict(inp_state, strict=True)
        self.out.load_state_dict(out_state, strict=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.inp(x)
        x = self.activation(x)
        x = self.out(x)
        return residual + x


def load_pieces(pieces_dir: Path | str) -> dict[int, dict[str, torch.Tensor]]:
    """Load all piece .pth files. Returns dict piece_index -> state_dict (weight, bias)."""
    pieces_dir = Path(pieces_dir)
    pieces: dict[int, Any] = {}
    for i in range(97):
        path = pieces_dir / f"piece_{i}.pth"
        state = torch.load(path, map_location=torch.device("cpu"), weights_only=True)
        # Normalize to state_dict with 'weight' and 'bias'
        if isinstance(state, dict):
            pieces[i] = state
        else:
            raise ValueError(f"piece_{i}.pth: expected state dict, got {type(state)}")
    return pieces


def classify_pieces(pieces: dict[int, dict[str, torch.Tensor]]) -> tuple[list[int], list[int], int | None]:
    """
    Classify pieces by weight shape.
    Returns (inp_indices, out_indices, final_index).
    inp = (96, 48), out = (48, 96), final = (1, 48).
    """
    inp_indices: list[int] = []
    out_indices: list[int] = []
    final_index: int | None = None
    for idx, state in pieces.items():
        shape = _get_weight_shape(state)
        if shape == INP_SHAPE:
            inp_indices.append(idx)
        elif shape == OUT_SHAPE:
            out_indices.append(idx)
        elif shape == FINAL_SHAPE:
            if final_index is not None:
                raise ValueError(f"Multiple final-layer pieces: {final_index} and {idx}")
            final_index = idx
        else:
            raise ValueError(f"piece_{idx} has unexpected shape {shape}")
    inp_indices.sort()
    out_indices.sort()
    if final_index is None:
        raise ValueError("No final-layer piece found")
    return inp_indices, out_indices, final_index


def get_candidate_blocks(
    pieces: dict[int, dict[str, torch.Tensor]],
) -> tuple[list[tuple[int, int]], list[int], list[int], int]:
    """
    Build the set of all 48×48 candidate blocks.
    Returns (candidate_blocks, inp_indices, out_indices, final_index).
    Each candidate block is (inp_piece_idx, out_piece_idx).
    """
    inp_indices, out_indices, final_index = classify_pieces(pieces)
    if len(inp_indices) != 48 or len(out_indices) != 48:
        raise ValueError(f"Expected 48 inp and 48 out pieces, got {len(inp_indices)} inp and {len(out_indices)} out")
    candidate_blocks = [(i, o) for i in inp_indices for o in out_indices]
    return candidate_blocks, inp_indices, out_indices, final_index


def build_block_from_pieces(
    pieces: dict[int, dict[str, torch.Tensor]],
    inp_piece_idx: int,
    out_piece_idx: int,
) -> BlockFromPieces:
    """Build a single Block module from two piece indices."""
    inp_state = pieces[inp_piece_idx]
    out_state = pieces[out_piece_idx]
    if _get_weight_shape(inp_state) != INP_SHAPE:
        raise ValueError(f"Piece {inp_piece_idx} is not an inp piece (expected shape {INP_SHAPE})")
    if _get_weight_shape(out_state) != OUT_SHAPE:
        raise ValueError(f"Piece {out_piece_idx} is not an out piece (expected shape {OUT_SHAPE})")
    return BlockFromPieces(inp_state, out_state)
