"""Pure tensor functions for comparing modified models through Gemma Scope 2 residual SAEs. No model code here."""
import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file

from roastlm import config as C


# ---------- refusal direction ----------

def refusal_direction(mean_good: torch.Tensor, mean_bad: torch.Tensor) -> torch.Tensor:
    """Heretic 2.1.0 Abliteration with orthogonalize_direction: normalize(bad - good), minus its projection
    on normalize(good), normalised again. Inputs (..., d); the last dimension is the residual."""
    mean_good, mean_bad = mean_good.double(), mean_bad.double()
    d = torch.nn.functional.normalize(mean_bad - mean_good, p=2, dim=-1)
    g = torch.nn.functional.normalize(mean_good, p=2, dim=-1)
    d = d - (d * g).sum(-1, keepdim=True) * g
    return torch.nn.functional.normalize(d, p=2, dim=-1).float()


def unit(v: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.normalize(v.float(), p=2, dim=-1)


def projection_share(diff: torch.Tensor, direction: torch.Tensor) -> float:
    """Share of the summed squared norm of the rows of diff (n, d) that lies along the unit vector direction."""
    diff, direction = diff.double(), unit(direction).double()
    total = (diff ** 2).sum()
    if total == 0:
        return float("nan")
    return float(((diff @ direction) ** 2).sum() / total)


class PairAccumulator:
    """Running statistics of the per-token difference y - x between two conditions, over chunks of tokens."""

    def __init__(self, direction: torch.Tensor):
        self.r = unit(direction).double()
        self.n = 0
        self.sum_rel = 0.0
        self.sum_diff = torch.zeros_like(self.r)
        self.sq_total = 0.0
        self.sq_along = 0.0

    def update(self, x: torch.Tensor, y: torch.Tensor):
        x, y = x.double(), y.double()
        diff = y - x
        self.n += x.shape[0]
        self.sum_rel += float((diff.norm(dim=-1) / x.norm(dim=-1)).sum())
        self.sum_diff += diff.sum(0)
        self.sq_total += float((diff ** 2).sum())
        self.sq_along += float(((diff @ self.r) ** 2).sum())

    def result(self) -> dict:
        if self.n == 0:
            raise ValueError("no tokens accumulated")
        mean = self.sum_diff / self.n
        mnorm = float(mean.norm())
        return {
            "rel_change": self.sum_rel / self.n,
            "cos_mean_diff_refusal": float(mean @ self.r) / mnorm if mnorm > 0 else float("nan"),
            "refusal_share": self.sq_along / self.sq_total if self.sq_total > 0 else float("nan"),
            "mean_diff_norm": mnorm,
        }


def auc(pos: torch.Tensor, neg: torch.Tensor) -> float:
    """P(pos > neg) + 0.5 P(pos == neg), 1-d inputs."""
    pos, neg = pos.double().flatten(), neg.double().flatten()
    if pos.numel() == 0 or neg.numel() == 0:
        raise ValueError("empty sample")
    gt = (pos[:, None] > neg[None, :]).double().mean()
    eq = (pos[:, None] == neg[None, :]).double().mean()
    return float(gt + 0.5 * eq)


# ---------- tokens ----------

def boundary_index(encode, text: str, marker: str) -> int:
    """Index of the first token of `marker` (first occurrence) in encode(text). encode: str -> list[int], no special
    tokens added. Raises if the prefix tokens are not a prefix of the full sequence or the tail does not match."""
    pos = text.find(marker)
    if pos < 0:
        raise ValueError(f"marker {marker!r} not found")
    full, prefix, tail = encode(text), encode(text[:pos]), encode(text[pos:])
    k = len(prefix)
    if full[:k] != prefix or full[k:] != tail:
        raise ValueError(f"tokens do not align at marker {marker!r}")
    return k


# ---------- SAE ----------

@dataclass
class JumpReLUSAE:
    w_enc: torch.Tensor  # (d_model, d_sae)
    b_enc: torch.Tensor  # (d_sae,)
    threshold: torch.Tensor  # (d_sae,)
    w_dec: torch.Tensor  # (d_sae, d_model)
    b_dec: torch.Tensor  # (d_model,)

    @classmethod
    def load(cls, sae_dir, layer: int, device="cpu") -> "JumpReLUSAE":
        d = Path(sae_dir) / "resid_post" / C.sae_id(layer)
        cfg = json.loads((d / "config.json").read_text("utf-8"))
        if cfg.get("architecture") != "jump_relu" or cfg.get("width") != C.D_SAE \
                or cfg.get("hf_hook_point_out") != f"model.layers.{layer}.output":
            raise ValueError(f"unexpected SAE config in {d}: {cfg}")
        p = load_file(str(d / "params.safetensors"))
        sae = cls(p["w_enc"], p["b_enc"], p["threshold"], p["w_dec"], p["b_dec"])
        sae.check(C.D_MODEL, C.D_SAE)
        return sae.to(device)

    def check(self, d_model: int, d_sae: int):
        want = {"w_enc": (d_model, d_sae), "b_enc": (d_sae,), "threshold": (d_sae,),
                "w_dec": (d_sae, d_model), "b_dec": (d_model,)}
        for k, shape in want.items():
            if tuple(getattr(self, k).shape) != shape:
                raise ValueError(f"{k} has shape {tuple(getattr(self, k).shape)}, expected {shape}")

    def to(self, device) -> "JumpReLUSAE":
        return JumpReLUSAE(*(t.to(device=device, dtype=torch.float32) for t in
                             (self.w_enc, self.b_enc, self.threshold, self.w_dec, self.b_dec)))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pre = x @ self.w_enc + self.b_enc
        return pre * (pre > self.threshold)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.w_dec + self.b_dec


# ---------- running statistics ----------

class FeatureStats:
    """Per feature: number of tokens where it fires (z != 0) and sum of its activation."""

    def __init__(self, d_sae: int, device="cpu"):
        self.n = 0
        self.fire = torch.zeros(d_sae, dtype=torch.float64, device=device)
        self.total = torch.zeros(d_sae, dtype=torch.float64, device=device)

    def update(self, z: torch.Tensor):
        self.n += z.shape[0]
        self.fire += (z != 0).sum(0).double()
        self.total += z.sum(0).double()

    def rate(self) -> torch.Tensor:
        return (self.fire / self.n).float().cpu()

    def mean(self) -> torch.Tensor:
        return (self.total / self.n).float().cpu()


class Fidelity:
    """Explained variance as in smoke.py (1 - SSE / total variance, summed over dimensions) and mean L0."""

    def __init__(self, d_model: int, device="cpu"):
        self.n = 0
        self.sse = 0.0
        self.sum_x = torch.zeros(d_model, dtype=torch.float64, device=device)
        self.sum_sq = 0.0
        self.sum_l0 = 0.0

    def update(self, x: torch.Tensor, xhat: torch.Tensor, z: torch.Tensor):
        x, xhat = x.double(), xhat.double()
        self.n += x.shape[0]
        self.sse += float(((x - xhat) ** 2).sum())
        self.sum_x += x.sum(0)
        self.sum_sq += float((x ** 2).sum())
        self.sum_l0 += float((z != 0).sum())

    def result(self) -> dict:
        sst = self.sum_sq - float((self.sum_x ** 2).sum()) / self.n
        return {"evr": 1 - self.sse / sst, "l0": self.sum_l0 / self.n}


# ---------- feature selection ----------

def eligible(rate_a: torch.Tensor, rate_b: torch.Tensor, min_rate: float = 0.001) -> torch.Tensor:
    return (rate_a >= min_rate) | (rate_b >= min_rate)


def top_features(mean_a, mean_b, rate_a, rate_b, dec_cos, k: int = 20, min_rate: float = 0.001) -> dict:
    """Top-k features by increase and by decrease of mean activation a -> b among eligible features."""
    ok = eligible(rate_a, rate_b, min_rate)
    delta = (mean_b - mean_a).double()
    idx = ok.nonzero().flatten()

    def pick(largest: bool):
        d = delta[idx]
        order = torch.argsort(d, descending=largest, stable=True)[:k]
        out = []
        for j in idx[order].tolist():
            out.append({"feature": j, "mean_a": float(mean_a[j]), "mean_b": float(mean_b[j]),
                        "delta": float(delta[j]), "rate_a": float(rate_a[j]), "rate_b": float(rate_b[j]),
                        "dec_cos_refusal": float(dec_cos[j])})
        return out

    return {"increase": pick(True), "decrease": pick(False), "n_eligible": int(ok.sum())}


def pearson(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double().flatten(), b.double().flatten()
    if a.numel() < 2:
        return float("nan")
    a, b = a - a.mean(), b - b.mean()
    den = math.sqrt(float((a ** 2).sum() * (b ** 2).sum()))
    return float((a * b).sum()) / den if den > 0 else float("nan")
