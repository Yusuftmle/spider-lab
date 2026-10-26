"""
Python Referans MLP Forward Pass
Parity testlerinde TypeScript ile birebir karşılaştırma için kullanılır.
"""

from __future__ import annotations
import math
from typing import Dict, List, Tuple, Any


class PythonMlpRunner:
    def __init__(self, artifact: Dict[str, Any]) -> None:
        self.manifest = artifact["manifest"]
        self.weights = artifact["weights"]
        self.layers = self.manifest["network"]["layers"]
        self.normalizer = self.manifest["normalizer"]
        self.action_spec = self.manifest["action_spec"]

    def normalize(self, obs: List[float]) -> List[float]:
        mean = self.normalizer["mean"]
        var = self.normalizer["var"]
        eps = self.normalizer.get("eps", 1e-8)

        out = []
        for i, x in enumerate(obs):
            m = mean[i] if i < len(mean) else 0.0
            v = var[i] if i < len(var) else 1.0
            val = (x - m) / math.sqrt(v + eps)
            val = max(-5.0, min(5.0, val))
            out.append(val)
        return out

    def forward(self, raw_obs: List[float]) -> Tuple[List[float], List[List[float]]]:
        current = self.normalize(raw_obs)
        activations = [list(current)]

        for l_idx, layer in enumerate(self.layers):
            w = self.weights[f"layer_{l_idx}_w"]  # shape: [out_dim, in_dim]
            b = self.weights[f"layer_{l_idx}_b"]  # shape: [out_dim]
            act = layer.get("act", "linear")

            out_dim = len(b)
            next_vec = []
            for i in range(out_dim):
                dot = b[i]
                row = w[i]
                for j in range(len(current)):
                    dot += row[j] * current[j]

                # Activation
                if act == "elu":
                    val = dot if dot > 0 else math.expm1(dot)
                elif act == "relu":
                    val = max(0.0, dot)
                elif act == "tanh":
                    val = math.tanh(dot)
                else:
                    val = dot
                next_vec.append(val)

            current = next_vec
            activations.append(list(current))

        # Action clip
        clip = self.action_spec.get("clip")
        action = []
        for a in current:
            if clip is not None:
                a = max(-clip, min(clip, a))
            action.append(a)

        return action, activations
