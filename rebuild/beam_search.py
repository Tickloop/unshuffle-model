"""Beam search to rebuild the model one block at a time."""

import logging
import time
from dataclasses import dataclass
from typing import Callable

import torch

from rebuild.model_builder import (
    BatchedModel,
    ModelState,
    batched_mse,
    build_model,
)
from rebuild.pieces import get_candidate_blocks, load_pieces
from rebuild.scorers import Scorer

logger = logging.getLogger(__name__)


@dataclass
class BeamSearchConfig:
    """Configuration for the beam search rebuild."""

    num_layers: int = 48
    beam_size: int | Callable[[int], int] = 5  # int or dynamic (step -> size)
    pieces_dir: str = "./pieces"
    final_layer_index: int = 85
    device: str = "cuda:0"
    eval_batch_size: int = 32  # number of candidate models to evaluate in parallel on GPU

    def get_beam_size(self, step: int) -> int:
        if callable(self.beam_size):
            return self.beam_size(step)
        return self.beam_size


def beam_search_rebuild(
    X: torch.Tensor,
    y: torch.Tensor,
    *,
    scorer: Scorer,
    config: BeamSearchConfig | None = None,
    beam_size: int | None = None,
    num_layers: int | None = None,
    pieces_dir: str | None = None,
    final_layer_index: int | None = None,
    device: str | None = None,
    eval_batch_size: int | None = None,
) -> tuple[ModelState, float]:
    """
    Rebuild the model by adding one block at a time, keeping the top beam_size
    candidates by score (lower is better). No piece is reused within a model.

    Returns (best_model_state, best_score).
    """
    cfg = config or BeamSearchConfig()
    if beam_size is not None:
        cfg = BeamSearchConfig(**{**cfg.__dict__, "beam_size": beam_size})
    if num_layers is not None:
        cfg = BeamSearchConfig(**{**cfg.__dict__, "num_layers": num_layers})
    if pieces_dir is not None:
        cfg = BeamSearchConfig(**{**cfg.__dict__, "pieces_dir": pieces_dir})
    if final_layer_index is not None:
        cfg = BeamSearchConfig(**{**cfg.__dict__, "final_layer_index": final_layer_index})
    if device is not None:
        cfg = BeamSearchConfig(**{**cfg.__dict__, "device": device})
    if eval_batch_size is not None:
        cfg = BeamSearchConfig(**{**cfg.__dict__, "eval_batch_size": eval_batch_size})

    dev = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    X = X.to(dev)
    y = y.to(dev)

    pieces = load_pieces(cfg.pieces_dir)
    candidate_blocks, _, _, final_idx = get_candidate_blocks(pieces)
    final_idx = cfg.final_layer_index

    # Beam: list of (score, ModelState)
    beam: list[tuple[float, ModelState]] = [(float("inf"), ModelState())]

    for step in range(cfg.num_layers):
        level_start = time.perf_counter()
        # Collect all valid (state, inp_idx, out_idx) to evaluate
        to_eval: list[tuple[ModelState, int, int]] = []
        for score, state in beam:
            for inp_idx, out_idx in candidate_blocks:
                if not state.can_add_block(inp_idx, out_idx):
                    continue
                new_state = state.add_block(inp_idx, out_idx)
                to_eval.append((new_state, inp_idx, out_idx))

        candidates: list[tuple[float, ModelState]] = []
        batch_size = cfg.eval_batch_size
        for i in range(0, len(to_eval), batch_size):
            batch = to_eval[i : i + batch_size]
            states_batch = [s for s, _, _ in batch]
            models = [build_model(pieces, s, final_idx) for s in states_batch]
            batched = BatchedModel(models)
            batched = batched.to(dev)
            batched.eval()
            with torch.no_grad():
                pred = batched(X)  # [B, N]
                mses = batched_mse(pred, y)  # [B]
            for j, (new_state, _, _) in enumerate(batch):
                candidates.append((mses[j].item(), new_state))

        if not candidates:
            raise RuntimeError(f"No valid candidates at step {step}: ran out of unused blocks?")
        # Keep best beam_size (lowest score)
        candidates.sort(key=lambda t: t[0])
        k = cfg.get_beam_size(step)
        beam = candidates[:k]
        elapsed = time.perf_counter() - level_start
        best_score_so_far = beam[0][0]
        msg = f"Level {step + 1}/{cfg.num_layers} done — best MSE: {best_score_so_far:.6f}, time: {elapsed:.2f}s"
        logger.info(msg)

    best_score, best_state = beam[0]
    return best_state, best_score


def default_beam_size(step: int, base: int = 5) -> int:
    """Example dynamic beam size (e.g. shrink near the end)."""
    return base
