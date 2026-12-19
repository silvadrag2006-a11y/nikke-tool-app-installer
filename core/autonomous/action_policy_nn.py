"""Lightweight pure-NumPy MLP action ranker for ambiguous hotspot selection.

SafetyGuard ALWAYS runs first as a hard veto; this neural network ONLY ranks the
remaining allowed candidates and learns online from exploration outcomes:
  +1.0 -> led to a new screen / cross-screen transition
   0.0 -> self-loop (stayed on the same screen)
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from .ui_graph import Hotspot, ScreenNode

FEATURE_DIM = 14


def extract_hotspot_features(
    hs: Hotspot,
    node: ScreenNode,
    in_whitelist: bool = False,
    self_loop_count: int = 0,
    cross_screen_count: int = 0,
) -> np.ndarray:
    """Encode a hotspot candidate into a fixed-length normalized feature vector."""
    x1, y1, x2, y2 = hs.box_norm
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    area = max(0.0, (x2 - x1) * (y2 - y1))
    dist_center = math.hypot(cx - 0.5, cy - 0.5) / 0.7071
    role = (hs.semantic_role or "").lower()
    src = (hs.source or "").lower()

    feats = np.array(
        [
            1.0 if src in ("vlm", "manual") else 0.0,
            1.0 if src == "ocr" else 0.0,
            1.0 if src == "red_dot" else 0.0,
            1.0 if src == "contour" else 0.0,
            1.0 if (hs.label and not hs.label.startswith(("red_dot_", "contour_"))) else 0.0,
            1.0 if hs.risk_level == "safe" else 0.0,
            1.0 if in_whitelist else 0.0,
            1.0 if role in ("nav", "enter", "story", "stage") else 0.0,
            1.0 if role in ("farm", "replay", "battle") else 0.0,
            1.0 if role in ("back", "close", "dismiss") else 0.0,
            min(1.0, area * 10.0),
            min(1.0, dist_center),
            min(1.0, self_loop_count / 5.0),
            min(1.0, (cross_screen_count + min(1, node.visit_count // 10)) / 5.0),
        ],
        dtype=np.float32,
    )
    return feats


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-clipped))


class ActionPolicyNN:
    """Tiny 2-layer MLP (14 -> 12 -> 1) trained online via SGD on exploration rewards."""

    def __init__(
        self,
        hidden_dim: int = 12,
        learning_rate: float = 0.08,
        seed: int = 1999,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.lr = learning_rate
        rng = np.random.default_rng(seed)
        # Sensible small initialization biased mildly toward labeled/nav actions.
        self.w1 = rng.normal(0.0, 0.2, size=(FEATURE_DIM, hidden_dim)).astype(np.float32)
        self.b1 = np.zeros((hidden_dim,), dtype=np.float32)
        self.w2 = rng.normal(0.0, 0.2, size=(hidden_dim, 1)).astype(np.float32)
        self.b2 = np.zeros((1,), dtype=np.float32)
        self.updates = 0

    def _forward(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = np.tanh(x @ self.w1 + self.b1)
        out = _sigmoid(h @ self.w2 + self.b2)
        return h, out

    def predict(self, x: np.ndarray) -> float:
        """Predict probability [0..1] that clicking this hotspot yields a useful transition."""
        _, out = self._forward(x.astype(np.float32))
        return float(out[0])

    def update(self, x: np.ndarray, reward: float) -> float:
        """One online SGD step minimizing binary cross-entropy against reward in [0, 1]."""
        x = x.astype(np.float32)
        y = float(max(0.0, min(1.0, reward)))
        h, out = self._forward(x)
        # BCE gradient wrt pre-sigmoid logit is (pred - y).
        d_logit = out - y  # shape (1,)
        d_w2 = np.outer(h, d_logit)
        d_b2 = d_logit
        d_h = (self.w2 @ d_logit) * (1.0 - h * h)
        d_w1 = np.outer(x, d_h)
        d_b1 = d_h

        self.w2 -= self.lr * d_w2
        self.b2 -= self.lr * d_b2
        self.w1 -= self.lr * d_w1
        self.b1 -= self.lr * d_b1
        self.updates += 1
        return float(out[0])

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "schema_version": "1.0",
            "feature_dim": FEATURE_DIM,
            "hidden_dim": self.hidden_dim,
            "lr": self.lr,
            "updates": self.updates,
            "w1": self.w1.tolist(),
            "b1": self.b1.tolist(),
            "w2": self.w2.tolist(),
            "b2": self.b2.tolist(),
        }
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: Path) -> ActionPolicyNN:
        path = Path(path)
        if not path.exists():
            return cls()
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        nn = cls(hidden_dim=int(raw.get("hidden_dim", 12)), learning_rate=float(raw.get("lr", 0.08)))
        nn.updates = int(raw.get("updates", 0))
        nn.w1 = np.array(raw["w1"], dtype=np.float32)
        nn.b1 = np.array(raw["b1"], dtype=np.float32)
        nn.w2 = np.array(raw["w2"], dtype=np.float32)
        nn.b2 = np.array(raw["b2"], dtype=np.float32)
        return nn
