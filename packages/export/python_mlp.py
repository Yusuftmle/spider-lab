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
        self.normalizer = self.manifest.get("normalizer", {})
        self.action_spec = self.manifest.get("action_spec", {})

        # Flexible layer detection (compatible with both network.layers and architecture.layers)
        if "network" in self.manifest and isinstance(self.manifest["network"].get("layers"), list):
            self.layers = [{"act": l.get("act", "linear")} for l in self.manifest["network"]["layers"]]
        elif "architecture" in self.manifest and isinstance(self.manifest["architecture"].get("layers"), list):
            arch = self.manifest["architecture"]
            default_act = arch.get("activation", "elu").lower()
            out_act = arch.get("output_activation", "linear").lower()
            num_layers = len(arch["layers"]) - 1
            self.layers = []
            for i in range(num_layers):
                is_out = (i == num_layers - 1)
                self.layers.append({"act": out_act if is_out else default_act})
        else:
            self.layers = []
            i = 0
            while f"layer_{i}_w" in self.weights:
                has_next = f"layer_{i+1}_w" in self.weights
                self.layers.append({"act": "elu" if has_next else "linear"})
                i += 1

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
        norm_obs = self.normalize(raw_obs)
        current = list(norm_obs)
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

        # Optional learned gated residual adapter (matches json_mlp.ts)
        adapter_cfg = (self.manifest.get("network") or {}).get("residual_adapter")
        if (
            isinstance(adapter_cfg, dict)
            and isinstance(adapter_cfg.get("layers"), list)
            and "adapter_gate_w" in self.weights
        ):
            gw = self.weights["adapter_gate_w"][0]
            gb = float(self.weights["adapter_gate_b"][0])
            g_sum = gb + sum(gw[j] * norm_obs[j] for j in range(min(len(gw), len(norm_obs))))
            g_val = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, g_sum))))
            ad_cur = list(norm_obs)
            for a_idx, a_layer in enumerate(adapter_cfg["layers"]):
                aw = self.weights[f"adapter_{a_idx}_w"]
                ab = self.weights[f"adapter_{a_idx}_b"]
                a_act = str(a_layer.get("act", "linear")).lower()
                ad_next = []
                for i in range(len(ab)):
                    dot = ab[i]
                    row = aw[i]
                    for j in range(len(ad_cur)):
                        dot += row[j] * ad_cur[j]
                    if a_act == "elu":
                        val = dot if dot > 0 else math.expm1(dot)
                    elif a_act == "relu":
                        val = max(0.0, dot)
                    elif a_act == "tanh":
                        val = math.tanh(dot)
                    else:
                        val = dot
                    ad_next.append(val)
                ad_cur = ad_next
            current = [current[i] + g_val * ad_cur[i] for i in range(len(current))]

        # Action clip
        clip = self.action_spec.get("clip")
        action = []
        for a in current:
            if clip is not None:
                a = max(-clip, min(clip, a))
            action.append(a)

        return action, activations
