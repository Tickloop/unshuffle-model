#!/usr/bin/env python3
"""
Harness to rebuild the trading model from pieces using beam search.

Usage:
  uv run python run_rebuild.py
  uv run python run_rebuild.py --beam-size 3 --num-layers 2   # smaller test
  uv run python run_rebuild.py --scorer mse
"""

import argparse
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from rebuild.beam_search import BeamSearchConfig, beam_search_rebuild
from rebuild.model_builder import build_model
from rebuild.pieces import load_pieces
from rebuild.scorers import MSEScorer


def load_historical_data(csv_path: str | Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Load historical_data.csv; return (X, y) as float32 tensors. y = pred (old model output to match)."""
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1, dtype=np.float32)
    # Columns: measurement_0..measurement_47, pred, true
    X = torch.from_numpy(data[:, :48])
    y = torch.from_numpy(data[:, 48])  # pred — match old model's predictions
    return X, y


def setup_logging(log_path: Path) -> None:
    """Configure root logger to write to log file and stdout."""
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    root.addHandler(fh)
    root.addHandler(sh)


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild model from pieces via beam search")
    parser.add_argument("--data", default="historical_data.csv", help="Path to historical_data.csv")
    parser.add_argument("--pieces-dir", default="pieces", help="Directory containing piece_*.pth")
    parser.add_argument("--final-layer", type=int, default=85, help="Piece index of final layer")
    parser.add_argument("--beam-size", type=int, default=5, help="Beam size (top-k candidates per step)")
    parser.add_argument("--num-layers", type=int, default=48, help="Number of blocks to add")
    parser.add_argument("--scorer", choices=["mse"], default="mse", help="Scoring heuristic")
    parser.add_argument("--device", default="cuda:0", help="Device for model and data (e.g. cuda:0)")
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=32,
        help="Number of candidate models to evaluate in parallel on GPU (default 32)",
    )
    args = parser.parse_args()

    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"run-{datetime.now().strftime('%Y%m%d-%H%M%S')}.log"
    setup_logging(log_path)

    logger = logging.getLogger(__name__)
    logger.info("=== Run args ===\n%s", "\n".join(f"  {k}: {v}" for k, v in vars(args).items()))

    X, y = load_historical_data(args.data)
    logger.info("Loaded data: X %s, y %s", X.shape, y.shape)

    if args.scorer == "mse":
        scorer = MSEScorer()
    else:
        raise ValueError(f"Unknown scorer: {args.scorer}")

    config = BeamSearchConfig(
        num_layers=args.num_layers,
        beam_size=args.beam_size,
        pieces_dir=args.pieces_dir,
        final_layer_index=args.final_layer,
        device=args.device,
        eval_batch_size=args.eval_batch_size,
    )

    logger.info(
        "Running beam search: beam_size=%s, num_layers=%s, device=%s, eval_batch_size=%s",
        config.beam_size,
        config.num_layers,
        config.device,
        config.eval_batch_size,
    )
    best_state, best_score = beam_search_rebuild(X, y, scorer=scorer, config=config)
    logger.info("Best MSE: %s", best_score)

    # Sanity: no repeated pieces (each piece used at most once)
    assert len(best_state.used_inp) == len(best_state.block_sequence)
    assert len(best_state.used_out) == len(best_state.block_sequence)
    logger.info("Block sequence (inp_idx, out_idx) — no piece reused:")
    for i, (inp, out) in enumerate(best_state.block_sequence):
        logger.info("  Layer %s: inp=piece_%s.pth, out=piece_%s.pth", i + 1, inp, out)

    # Verification
    pieces = load_pieces(config.pieces_dir)
    model = build_model(pieces, best_state, config.final_layer_index)
    model.eval()
    dev = torch.device(config.device if torch.cuda.is_available() else "cpu")
    model = model.to(dev)
    X_dev = X.to(dev)
    y_dev = y.to(dev)
    with torch.no_grad():
        pred = model(X_dev)
        if pred.dim() > 1:
            pred = pred.squeeze(-1)
        mse = torch.nn.functional.mse_loss(pred, y_dev).item()
    logger.info("Verification MSE: %s", mse)

    # Build comma-separated ordering of layer checkpoints (forward pass order)
    ordering: list[int] = []
    for inp, out in best_state.block_sequence:
        ordering.append(inp)
        ordering.append(out)
    ordering.append(config.final_layer_index)
    ordering_str = ",".join(map(str, ordering))
    logger.info("Layer checkpoints (forward order): %s", ordering_str)


if __name__ == "__main__":
    main()
