"""Modular scoring heuristics for ranking candidate models."""

from typing import Protocol

import torch


class Scorer(Protocol):
    """Protocol for scoring a model on (X, y). Lower score = better."""

    def __call__(self, model: torch.nn.Module, X: torch.Tensor, y: torch.Tensor) -> float: ...


class MSEScorer:
    """Mean squared error between model(X) and y. Lower is better."""

    def __call__(self, model: torch.nn.Module, X: torch.Tensor, y: torch.Tensor) -> float:
        model.eval()
        with torch.no_grad():
            pred = model(X)
            if pred.shape != y.shape:
                pred = pred.squeeze(-1)
            mse = torch.nn.functional.mse_loss(pred, y).item()
        return mse
