#!/usr/bin/env python3
"""Deterministic Zero-Gradient 9-Tensor Closed-Form Patch Builder (`fwCalOnly` / `withProt`).

Implements the exact locked closed-form weight-editing prescription for ResCSA C0
(552.47M unique parameters, 1.75B pretraining tokens, seed 42):

  - **Stage A (L17 Common-Mode QK Attenuation):**
    Top-2 float64 eigenvectors ``U_2`` of uncentered pre-``k_norm`` ``c_k(h_bar_k)``
    second moment over 128 FineWeb-Edu calibration docs (32,768 chunks), forming
    ``P = I_128 - 0.60 U_2 U_2^T`` (retaining 40% amplitude / 16% squared norm in
    ``span(U_2)``), composed on ``L17.c_k`` with ``D_ck = D(0.20, 0.40, 1.0, 1.0)``
    and applied to ``L17.q_proj`` heads ``{0, 1, 2, 4, 14}``.
  - **Pass 2 (Sequential Post-QK L17 Second Moment):**
    Temporarily loads Stage-A ``L17 {c_k, q_proj}`` and collects uncentered float64
    ``o_proj`` input second moment ``Sigma_{z,fw}^{(17,post)}`` over the first 64
    FineWeb-Edu docs (131,072 tokens), then restores clean ``L17``.
  - **Stage B (RoPE-Band Reshaping & Ridge-Filtered W_O Balancing):**
    In exact execution order:
      1. ``L13 c_k``, ``L21 c_k`` with ``D_band = D(0.10, 0.25, 1.5, 1.5)``, ``lam_fw_h = 2.0``
      2. ``L17 o_proj`` (post-QK ``cov_z``), ``L13 o_proj``, ``L21 o_proj``,
         ``L24 o_proj``, ``L20 o_proj``.
    Primary ``fwCalOnly`` uses ``lam_prot = 0.0`` everywhere (100% FineWeb-Edu
    covariances). Passing ``--with-prot`` reproduces the side-by-side ``withProt``
    variant using carrier-only ``lam_prot`` (``L17: 0.3, L13: 0.2, L21: 0.5``).

Scope disclosure:
  "Zero-gradient" refers strictly to executing this locked discrete 9-tensor
  prescription without backpropagation or optimizer states; prior mechanistic
  diagnosis and hyperparameter discovery used labeled FIT/DEV retrieval feedback
  (1.51 h GPU across 88 DEV configurations).

Outputs strictly safe ``.safetensors`` weight replacement patches (zero pickle files).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from safetensors.torch import save_file as safetensors_save_file

# ---------------------------------------------------------------------------
# 1. Locked Architecture & Recipe Constants
# ---------------------------------------------------------------------------

EXPECTED_BASE_CKPT_SHA256 = "a1b6c19884e8ccd3570bff48b748a85920aed00083470dc591b51f8e0153b543"
EXPECTED_FWCAL_ONLY_SD_SHA256 = "9522d30b531e45cf865e72fa72f4aaa9fb525f33c3b1f7cd899386f1e5bec34e"
EXPECTED_WITHPROT_SD_SHA256 = "d0279d1aaef67114d5f08e823ca762d77daf4fb19b3d2f890c082cb7e8acafad"

# Split-half RoPE 4-band indices inside head_dim = 128: pair p in 0..63 occupies (p, p + 64).
ROPE_BAND_DIMS: tuple[list[int], ...] = (
    list(range(0, 16)) + list(range(64, 80)),      # Band 0: high-freq
    list(range(16, 32)) + list(range(80, 96)),     # Band 1: mid-high
    list(range(32, 48)) + list(range(96, 112)),    # Band 2: mid-low
    list(range(48, 64)) + list(range(112, 128)),   # Band 3: low-freq / quasi-NoPE
)

BESPOKE_9_TENSOR_NAMES: tuple[str, ...] = (
    "model.layers.13.self_attn.c_k.weight",
    "model.layers.13.self_attn.o_proj.weight",
    "model.layers.17.self_attn.c_k.weight",
    "model.layers.17.self_attn.o_proj.weight",
    "model.layers.17.self_attn.q_proj.weight",
    "model.layers.20.self_attn.o_proj.weight",
    "model.layers.21.self_attn.c_k.weight",
    "model.layers.21.self_attn.o_proj.weight",
    "model.layers.24.self_attn.o_proj.weight",
)

LOCKED_PROTECTED_PHASES: tuple[int, ...] = (0, 3, 4, 5, 6)

_SELF_ATTN_PARAM_RE = re.compile(r"^model\.layers\.(\d+)\.self_attn\.(.+)$")
_ALLOWED_SELF_ATTN_LEAVES: frozenset[str] = frozenset(
    {
        "q_proj.weight",
        "k_proj.weight",
        "v_proj.weight",
        "o_proj.weight",
        "c_k.weight",
        "c_v.weight",
        "z_k",
        "z_v",
        "b_k",
        "b_v",
    }
)
_QK_NORM_LEAVES: frozenset[str] = frozenset({"q_norm.weight", "k_norm.weight"})
_HOOK_ATTRS: tuple[str, ...] = (
    "_forward_hooks",
    "_forward_pre_hooks",
    "_backward_hooks",
    "_backward_pre_hooks",
    "_full_backward_hooks",
    "_full_backward_pre_hooks",
)


def get_recipe_config(*, with_prot: bool = False) -> dict[str, Any]:
    """Return the exact locked 9-tensor closed-form recipe (`fwCalOnly` or `withProt`)."""
    return {
        "recipe_name": "CAND_R6_P2_withProt" if with_prot else "CAND_R6_P2_fwCalOnly",
        "variant": "withProt" if with_prot else "fwCalOnly",
        "base_model_id": "c0_1p75b_s42",
        "base_ckpt_sha256": EXPECTED_BASE_CKPT_SHA256,
        "deterministic_seed": 0,
        "dtype": "torch.bfloat16",
        "post_qk_l17_n_docs": 64,
        "protected_phase_cov_used": bool(with_prot),
        "operators": {
            "L17_qk_common_mode": {
                "layer": 17,
                "heads": [0, 1, 2, 4, 14],
                "top_k": 2,
                "eta_k": 0.60,
                "eta_q": 0.60,
                "ck_band_scales": [0.20, 0.40, 1.0, 1.0],
                "wq_band_scales": [1.0, 1.0, 1.0, 1.0],
                "lam_fw_h": 0.0,
            },
            "L13_ck_rope": {
                "layer": 13,
                "band_scales": [0.10, 0.25, 1.5, 1.5],
                "lam_fw_h": 2.0,
            },
            "L21_ck_rope": {
                "layer": 21,
                "band_scales": [0.10, 0.25, 1.5, 1.5],
                "lam_fw_h": 2.0,
            },
            "L17_wo_gain": {
                "layer": 17,
                "carrier_head_gains": {0: 5.5, 1: 5.5, 2: 5.5, 4: 3.0, 14: 1.5},
                "carrier_lam_fw_post_qk": 20.0,
                "carrier_lam_prot": 0.3 if with_prot else 0.0,
                "saboteur_head_gains": {5: -0.7},
                "saboteur_lam_fw_post_qk": 15.0,
            },
            "L13_wo_gain": {
                "layer": 13,
                "carrier_head_gains": {15: 3.0, 4: 3.0, 6: 3.0, 0: 3.0, 7: 3.0},
                "carrier_lam_fw": 10.0,
                "carrier_lam_prot": 0.2 if with_prot else 0.0,
                "saboteur_head_gains": {3: -0.6, 12: -0.5},
                "saboteur_lam_fw": 15.0,
            },
            "L21_wo_gain": {
                "layer": 21,
                "carrier_head_gains": {14: 3.2, 4: 3.2, 6: 3.2, 13: 3.2, 8: 3.2},
                "carrier_lam_fw": 10.0,
                "carrier_lam_prot": 0.5 if with_prot else 0.0,
                "saboteur_head_gains": {7: -0.6, 5: -0.5},
                "saboteur_lam_fw": 15.0,
            },
            "L24_wo_gain": {
                "layer": 24,
                "carrier_head_gains": {1: 2.5, 13: 1.5, 7: 1.0, 9: 1.0},
                "carrier_lam_fw": 10.0,
            },
            "L20_wo_gain": {
                "layer": 20,
                "carrier_head_gains": {0: 2.0, 11: 1.5},
                "carrier_lam_fw": 10.0,
            },
        },
    }


# ---------------------------------------------------------------------------
# 2. Built-In Zero-Gradient AST Static Auditor
# ---------------------------------------------------------------------------

_FORBIDDEN_IMPORT_PREFIXES: tuple[str, ...] = (
    "torch.optim",
    "torch.autograd",
    "torch.func",
    "functorch",
    "bitsandbytes.optim",
)
_FORBIDDEN_IMPORTED_SYMBOLS: frozenset[str] = frozenset(
    {
        "optim",
        "autograd",
        "enable_grad",
        "set_grad_enabled",
        "jacrev",
        "jacfwd",
        "vjp",
        "jvp",
        "grad_and_value",
        "value_and_grad",
        "Optimizer",
    }
)
_FORBIDDEN_ATTR_NAMES: frozenset[str] = frozenset(
    {
        "backward",
        "enable_grad",
        "zero_grad",
        "jacrev",
        "jacfwd",
        "vjp",
        "jvp",
        "grad_and_value",
        "value_and_grad",
        "register_backward_hook",
        "register_full_backward_hook",
        "register_full_backward_pre_hook",
        "retain_grad",
        "Optimizer",
    }
)
_DYNAMIC_ATTR_BAN: frozenset[str] = frozenset(
    {
        "backward",
        "enable_grad",
        "set_grad_enabled",
        "requires_grad_",
        "zero_grad",
        "grad",
        "optim",
        "autograd",
    }
)


def _dotted_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return None


def _is_literal_false(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value is False


class _ZeroGradASTVisitor(ast.NodeVisitor):
    """AST visitor asserting absence of backpropagation, autograd, and optimizers."""

    def __init__(self, filename: str) -> None:
        self.filename = filename
        self.violations: list[dict[str, Any]] = []
        self._banned_aliases: set[str] = set()
        self._torch_aliases: set[str] = {"torch"}

    def _add(self, node: ast.AST, rule: str, detail: str) -> None:
        self.violations.append(
            {
                "file": self.filename,
                "line": int(getattr(node, "lineno", 0)),
                "col": int(getattr(node, "col_offset", 0)),
                "rule": rule,
                "detail": detail,
            }
        )

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            name = alias.name
            if name == "torch":
                self._torch_aliases.add(alias.asname or "torch")
            if any(name == p or name.startswith(p + ".") for p in _FORBIDDEN_IMPORT_PREFIXES):
                self._add(node, "forbidden_import", f"import {name}")
                self._banned_aliases.add(alias.asname or name.split(".")[0])
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        mod = node.module or ""
        if any(mod == p or mod.startswith(p + ".") for p in _FORBIDDEN_IMPORT_PREFIXES):
            self._add(node, "forbidden_import_from", f"from {mod} import ...")
            for alias in node.names:
                self._banned_aliases.add(alias.asname or alias.name)
        elif mod == "torch":
            for alias in node.names:
                if alias.name in _FORBIDDEN_IMPORTED_SYMBOLS:
                    self._add(node, "forbidden_torch_symbol", f"from torch import {alias.name}")
                    self._banned_aliases.add(alias.asname or alias.name)
        self.generic_visit(node)

    def _check_requires_grad_assign(
        self, target: ast.AST, value: ast.AST | None, node: ast.AST
    ) -> None:
        if isinstance(target, ast.Attribute) and target.attr == "requires_grad":
            if value is None or not _is_literal_false(value):
                self._add(
                    node,
                    "forbidden_requires_grad_assign",
                    f"assignment to {_dotted_name(target) or '*.requires_grad'} must only be False",
                )
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                self._check_requires_grad_assign(elt, None, node)

    def visit_Assign(self, node: ast.Assign) -> None:
        for tgt in node.targets:
            self._check_requires_grad_assign(tgt, node.value, node)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self._check_requires_grad_assign(node.target, node.value, node)
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        dotted = _dotted_name(node) or ""
        root = dotted.split(".", 1)[0] if dotted else ""
        if node.attr in _FORBIDDEN_ATTR_NAMES:
            self._add(node, "forbidden_attribute", f"attribute .{node.attr} ({dotted})")
        elif node.attr == "optim" and (
            root in self._torch_aliases or ".optim" in dotted or dotted == "optim"
        ):
            self._add(node, "forbidden_optim", f"attribute access {dotted}")
        elif node.attr == "autograd" and (
            root in self._torch_aliases or ".autograd" in dotted or dotted == "autograd"
        ):
            self._add(node, "forbidden_autograd", f"attribute access {dotted}")
        elif node.attr == "grad" and (
            "autograd" in dotted
            or (root in self._torch_aliases and ".func." in dotted)
            or dotted == "autograd.grad"
        ):
            self._add(node, "forbidden_autograd_grad", f"attribute access {dotted}")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        dotted = _dotted_name(node.func) or ""
        if isinstance(node.func, ast.Name) and node.func.id in self._banned_aliases:
            self._add(node, "forbidden_banned_alias_call", f"call to banned import {node.func.id}")
        if dotted in {"enable_grad", "torch.enable_grad"}:
            self._add(node, "forbidden_enable_grad", f"call to {dotted}()")
        if dotted.endswith("set_grad_enabled"):
            if not (len(node.args) == 1 and not node.keywords and _is_literal_false(node.args[0])):
                self._add(
                    node,
                    "forbidden_set_grad_enabled",
                    f"call to {dotted}(...) must only pass literal False",
                )
        if dotted.endswith(".requires_grad_"):
            if not (len(node.args) == 1 and not node.keywords and _is_literal_false(node.args[0])):
                self._add(
                    node,
                    "forbidden_requires_grad",
                    f"call to {dotted}(...) must only pass literal False",
                )
        if dotted in {"getattr", "builtins.getattr"} and len(node.args) >= 2:
            arg1 = node.args[1]
            if isinstance(arg1, ast.Constant) and isinstance(arg1.value, str):
                if arg1.value in _DYNAMIC_ATTR_BAN:
                    self._add(
                        node,
                        "forbidden_dynamic_getattr",
                        f"getattr(..., {arg1.value!r}) is forbidden",
                    )
        if dotted in {"__import__", "importlib.import_module"} and len(node.args) >= 1:
            arg0 = node.args[0]
            if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                if any(
                    arg0.value == p or arg0.value.startswith(p + ".")
                    for p in _FORBIDDEN_IMPORT_PREFIXES
                ):
                    self._add(
                        node,
                        "forbidden_dynamic_import",
                        f"dynamic import of {arg0.value!r} is forbidden",
                    )
        for kw in node.keywords:
            if kw.arg == "requires_grad" and not _is_literal_false(kw.value):
                self._add(
                    node,
                    "forbidden_requires_grad_kwarg",
                    f"requires_grad keyword must be literal False in {dotted}()",
                )
        self.generic_visit(node)


def audit_zero_gradient_source(source: str, filename: str = "<string>") -> dict[str, Any]:
    """Audit Python source code via AST to verify zero gradient / optimizer usage."""
    tree = ast.parse(source, filename=filename)
    visitor = _ZeroGradASTVisitor(filename=filename)
    visitor.visit(tree)
    return {
        "ok": len(visitor.violations) == 0,
        "file": filename,
        "num_violations": len(visitor.violations),
        "violations": visitor.violations,
    }


def assert_zero_gradient_files(paths: Iterable[str | Path]) -> dict[str, Any]:
    """Run AST zero-gradient verification on all supplied Python files."""
    checked: list[str] = []
    violations: list[dict[str, Any]] = []
    for p in sorted({Path(x).resolve() for x in paths}, key=lambda x: str(x).lower()):
        src = p.read_text(encoding="utf-8")
        res = audit_zero_gradient_source(src, filename=p.name)
        checked.append(p.name)
        violations.extend(res["violations"])
    report = {
        "ok": len(violations) == 0,
        "files_checked": checked,
        "num_violations": len(violations),
        "violations": violations,
    }
    if not report["ok"]:
        summary = "; ".join(
            f"{v['file']}:{v['line']} [{v['rule']}] {v['detail']}" for v in violations[:10]
        )
        raise RuntimeError(f"ZERO-GRADIENT AST AUDIT FAILED: {summary}")
    return report


# ---------------------------------------------------------------------------
# 3. Helpers: Hashing, Whitelist, Hook Checks, Deterministic Runtime
# ---------------------------------------------------------------------------


def _sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _state_dict_sha256(sd: Mapping[str, torch.Tensor]) -> str:
    """Canonical bit-exact SHA-256 across sorted state_dict keys, dtypes, shapes, and raw bytes."""
    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(b"|")
        h.update(str(t.dtype).encode("utf-8"))
        h.update(b"|")
        h.update(repr(tuple(t.shape)).encode("utf-8"))
        h.update(b"|")
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _is_whitelisted_param(name: str) -> bool:
    m = _SELF_ATTN_PARAM_RE.match(name)
    if m is None:
        return False
    leaf = m.group(2)
    return leaf not in _QK_NORM_LEAVES and leaf in _ALLOWED_SELF_ATTN_LEAVES


def _is_qk_norm_param(name: str) -> bool:
    m = _SELF_ATTN_PARAM_RE.match(name)
    return m is not None and m.group(2) in _QK_NORM_LEAVES


def _assert_zero_hooks(model: torch.nn.Module, context: str = "") -> None:
    total = 0
    for _, mod in model.named_modules():
        for attr in _HOOK_ATTRS:
            total += len(getattr(mod, attr, {}))
    if total != 0:
        raise AssertionError(f"HOOK AUDIT VIOLATION ({context}): total_hooks={total}")


def _configure_deterministic_runtime(seed: int = 0) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def _load_rescsa_model(
    base_ckpt: Path,
    *,
    rescsa_repo: Path | None,
    device: str,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.nn.Module:
    if rescsa_repo is not None:
        repo_str = str(rescsa_repo.resolve())
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)
    from rescsa.model import ResCSAConfig, ResCSAForCausalLM

    ck = torch.load(base_ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    if not isinstance(cfg, ResCSAConfig):
        raise TypeError(f"Expected ResCSAConfig in {base_ckpt}, got {type(cfg)!r}")
    model = ResCSAForCausalLM(cfg).to(device="cpu", dtype=dtype)
    model.load_state_dict(ck["model"], strict=True)
    model = model.to(device=device, dtype=dtype).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    _assert_zero_hooks(model, context="after _load_rescsa_model")
    return model


# ---------------------------------------------------------------------------
# 4. Faithful Closed-Form Linear Operators (Eqs. 2-5 in Paper)
# ---------------------------------------------------------------------------


def _norm_cov(sigma: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Trace-normalize uncentered second moment: Sigma / max(tr(Sigma)/d, 1e-8)."""
    s = sigma.float()
    d = s.shape[0]
    mean_eig = float(torch.trace(s).item()) / float(d)
    return s / max(mean_eig, eps)


def build_ridge_nullspace_filter(
    *,
    dim: int,
    cov_fw: torch.Tensor | None = None,
    lam_fw: float = 0.0,
    cov_prot: torch.Tensor | None = None,
    lam_prot: float = 0.0,
) -> torch.Tensor:
    """Solve ``F = (I + lam_fw * S_fw + lam_prot * S_prot)^{-1}`` in float64, returning float32."""
    mat = torch.eye(dim, dtype=torch.float64)
    if cov_fw is not None and lam_fw > 0.0:
        mat = mat + float(lam_fw) * _norm_cov(cov_fw).double()
    if cov_prot is not None and lam_prot > 0.0:
        mat = mat + float(lam_prot) * _norm_cov(cov_prot).double()
    filt = torch.linalg.solve(mat, torch.eye(dim, dtype=torch.float64))
    return filt.float()


def _make_pair_diag_128(band_scales: Sequence[float] | None = None) -> torch.Tensor:
    diag = torch.ones(128, dtype=torch.float32)
    if band_scales is not None:
        if len(band_scales) != 4:
            raise ValueError(f"Expected 4 RoPE band scales, got {len(band_scales)}")
        for b_idx, sc in enumerate(band_scales):
            for d_i in ROPE_BAND_DIMS[b_idx]:
                diag[d_i] = float(sc)
    return diag


def apply_qk_common_mode_proj(
    sd: dict[str, torch.Tensor],
    layer: int,
    heads: Sequence[int],
    *,
    cov_k_fw: torch.Tensor,
    top_k: int = 2,
    eta_k: float = 0.60,
    eta_q: float = 0.60,
    ck_band_scales: Sequence[float] | None = None,
    wq_band_scales: Sequence[float] | None = None,
) -> None:
    """Stage A (Eq. 2): rank-2 common-mode attenuation ``P = I - 0.60 U_2 U_2^T`` + RoPE band diag."""
    eye128 = torch.eye(128, dtype=torch.float64)
    _, evecs = torch.linalg.eigh(cov_k_fw.double())
    u_k = evecs[:, -int(top_k) :]
    proj = u_k @ u_k.T
    p_k = eye128 - float(eta_k) * proj
    p_q = eye128 - float(eta_q) * proj

    ck_key = f"model.layers.{layer}.self_attn.c_k.weight"
    if not _is_whitelisted_param(ck_key):
        raise ValueError(f"Non-whitelisted parameter: {ck_key}")
    w_ck = sd[ck_key].float().double()
    d_ck = torch.diag(_make_pair_diag_128(band_scales=ck_band_scales).double())
    m_k = d_ck @ p_k
    dw_ck = (m_k - eye128) @ w_ck
    sd[ck_key] = (w_ck + dw_ck).to(dtype=sd[ck_key].dtype)

    wq_key = f"model.layers.{layer}.self_attn.q_proj.weight"
    if not _is_whitelisted_param(wq_key):
        raise ValueError(f"Non-whitelisted parameter: {wq_key}")
    w_q = sd[wq_key].float().clone()
    d_q = torch.diag(_make_pair_diag_128(band_scales=wq_band_scales).double())
    m_q = d_q @ p_q
    for h in heads:
        hi = int(h)
        r0, r1 = hi * 128, (hi + 1) * 128
        w_h = w_q[r0:r1, :].double()
        dw_h = (m_q - eye128) @ w_h
        w_q[r0:r1, :] = (w_h + dw_h).float()
    sd[wq_key] = w_q.to(dtype=sd[wq_key].dtype)


def apply_ck_rope_band_reshape(
    sd: dict[str, torch.Tensor],
    layer: int,
    *,
    band_scales: Sequence[float],
    cov_h_fw: torch.Tensor | None = None,
    lam_fw_h: float = 0.0,
) -> None:
    """Stage B (Eq. 3): ridge-filtered compressed-key RoPE-band reshaping (never touches local k_proj)."""
    key = f"model.layers.{layer}.self_attn.c_k.weight"
    if not _is_whitelisted_param(key):
        raise ValueError(f"Non-whitelisted parameter: {key}")
    w_mat = sd[key].float().clone()
    diag = _make_pair_diag_128(band_scales=band_scales)
    dw = (diag[:, None] - 1.0) * w_mat
    if cov_h_fw is not None and lam_fw_h > 0.0:
        f_h = build_ridge_nullspace_filter(dim=1024, cov_fw=cov_h_fw, lam_fw=lam_fw_h)
        dw = dw @ f_h
    sd[key] = (w_mat + dw).to(dtype=sd[key].dtype)


def apply_wo_nullspace_gain(
    sd: dict[str, torch.Tensor],
    layer: int,
    head_gains: Mapping[int, float],
    *,
    cov_z_fw: torch.Tensor,
    lam_fw: float = 0.0,
    cov_z_prot: torch.Tensor | None = None,
    lam_prot: float = 0.0,
) -> None:
    """Stage B (Eqs. 4-5): head-selective Ridge-filtered native ``o_proj`` carrier/saboteur edit."""
    key = f"model.layers.{layer}.self_attn.o_proj.weight"
    if not _is_whitelisted_param(key):
        raise ValueError(f"Non-whitelisted parameter: {key}")
    w_mat = sd[key].float().clone()
    for h, alpha in head_gains.items():
        if abs(float(alpha)) < 1e-12:
            continue
        hi = int(h)
        c0, c1 = hi * 128, (hi + 1) * 128
        f_h = build_ridge_nullspace_filter(
            dim=128,
            cov_fw=cov_z_fw[hi],
            lam_fw=lam_fw,
            cov_prot=cov_z_prot[hi] if cov_z_prot is not None else None,
            lam_prot=lam_prot,
        )
        w_h = w_mat[:, c0:c1]
        w_mat[:, c0:c1] = w_h + float(alpha) * (w_h @ f_h)
    sd[key] = w_mat.to(dtype=sd[key].dtype)


# ---------------------------------------------------------------------------
# 5. Uncentered float64 Second-Moment Collectors (Pass 1, Optional Prot, Pass 2)
# ---------------------------------------------------------------------------


@torch.inference_mode()
def _collect_fw_pass1_stats(
    model: torch.nn.Module,
    fw_ids: np.ndarray,
    *,
    device: str,
    batch_size: int = 8,
) -> dict[str, dict[int, torch.Tensor]]:
    z_layers = (13, 20, 21, 24)
    h_layers = (13, 21)
    cov_z = {L: torch.zeros((16, 128, 128), dtype=torch.float64, device=device) for L in z_layers}
    cov_h = {L: torch.zeros((1024, 1024), dtype=torch.float64, device=device) for L in h_layers}
    cov_k17 = torch.zeros((128, 128), dtype=torch.float64, device=device)
    total_toks = 0
    total_chunks = 0

    handles = []
    try:
        for L in z_layers:
            att = model.model.layers[L].self_attn

            def _make_o_pre(li: int):
                def _hook(_mod, args):
                    z = args[0]
                    bsz, seq_len, _ = z.shape
                    zh = z.view(bsz * seq_len, 16, 128).float()
                    cov_z[li] += torch.einsum("nhd,nhe->hde", zh, zh).double()

                return _hook

            handles.append(att.o_proj.register_forward_pre_hook(_make_o_pre(L)))

        for L in h_layers:
            att = model.model.layers[L].self_attn

            def _make_h_pre(li: int):
                def _hook(_mod, args):
                    h = args[0]
                    bsz, seq_len, dim = h.shape
                    hf = h.reshape(bsz * seq_len, dim).float()
                    cov_h[li] += (hf.T @ hf).double()

                return _hook

            handles.append(att.register_forward_pre_hook(_make_h_pre(L)))

        att17 = model.model.layers[17].self_attn

        def _hook_k17(_mod, args):
            nonlocal cov_k17
            h = args[0]
            bsz, seq_len, dim = h.shape
            n_chunks = seq_len // 8
            hw = h[:, : n_chunks * 8, :].view(bsz, n_chunks, 8, dim)
            ak = torch.softmax(torch.einsum("bjwd,wd->bjw", hw, att17.z_k) + att17.b_k, dim=-1)
            hb = (ak.unsqueeze(-1) * hw).sum(dim=2)
            kr = att17.c_k(hb).float().reshape(-1, 128)
            cov_k17 += (kr.T @ kr).double()

        handles.append(att17.register_forward_pre_hook(_hook_k17))

        for b0 in range(0, len(fw_ids), batch_size):
            b1 = min(b0 + batch_size, len(fw_ids))
            x = torch.from_numpy(fw_ids[b0:b1]).to(device=device, dtype=torch.long)
            _ = model.model(x)
            total_toks += (b1 - b0) * int(fw_ids.shape[1])
            total_chunks += (b1 - b0) * (int(fw_ids.shape[1]) // 8)
    finally:
        for handle in handles:
            handle.remove()
    _assert_zero_hooks(model, context="after _collect_fw_pass1_stats")

    return {
        "cov_z": {L: (cov_z[L] / total_toks).cpu().float() for L in z_layers},
        "cov_h": {L: (cov_h[L] / total_toks).cpu().float() for L in h_layers},
        "cov_k_raw": {17: (cov_k17 / total_chunks).cpu().float()},
    }


@torch.inference_mode()
def _collect_fit_prot_cov_z(
    model: torch.nn.Module,
    prot_token_ids: np.ndarray,
    prot_phase_mod8: np.ndarray,
    *,
    prot_phases: Sequence[int] = LOCKED_PROTECTED_PHASES,
    device: str,
    batch_size: int = 64,
) -> dict[int, torch.Tensor]:
    """Optional (`withProt` only): uncentered float64 ``o_proj`` second moment at scoring token."""
    layers = (13, 17, 21)
    prot_set = [int(p) for p in prot_phases]
    z_cov = {L: torch.zeros((16, 128, 128), dtype=torch.float64, device=device) for L in layers}
    n_prot = 0
    buf: dict[int, torch.Tensor] = {}

    handles = []
    try:
        for L in layers:
            att = model.model.layers[L].self_attn

            def _make_o_pre(li: int):
                def _hook(_mod, args):
                    buf[li] = args[0][:, -1, :].view(-1, 16, 128).detach()

                return _hook

            handles.append(att.o_proj.register_forward_pre_hook(_make_o_pre(L)))

        for b0 in range(0, len(prot_token_ids), batch_size):
            b1 = min(b0 + batch_size, len(prot_token_ids))
            x = torch.from_numpy(prot_token_ids[b0:b1]).to(device=device, dtype=torch.long)
            _ = model.model(x)
            pm = torch.from_numpy(np.isin(prot_phase_mod8[b0:b1], prot_set)).to(device=device)
            if pm.any():
                n_prot += int(pm.sum().item())
                for L in layers:
                    zh = buf[L][pm].float()
                    z_cov[L] += torch.einsum("nhd,nhe->hde", zh, zh).double()
            buf.clear()
    finally:
        for handle in handles:
            handle.remove()
    _assert_zero_hooks(model, context="after _collect_fit_prot_cov_z")
    if n_prot <= 0:
        raise ValueError("No protected-phase prompts found for withProt calibration.")
    return {L: (z_cov[L] / n_prot).cpu().float() for L in layers}


@torch.inference_mode()
def _collect_post_qk_l17_cov_z(
    model: torch.nn.Module,
    clean_sd: Mapping[str, torch.Tensor],
    stage_a_sd: Mapping[str, torch.Tensor],
    fw_ids_64: np.ndarray,
    *,
    device: str,
    batch_size: int = 8,
) -> torch.Tensor:
    """Pass 2 (Algorithm 1): collect post-QK ``L17 o_proj`` second moment on first 64 docs."""
    stage_keys = ("model.layers.17.self_attn.c_k.weight", "model.layers.17.self_attn.q_proj.weight")
    pmap = dict(model.named_parameters())
    cov_z17 = torch.zeros((16, 128, 128), dtype=torch.float64, device=device)
    total = 0

    for k in stage_keys:
        pmap[k].data.copy_(stage_a_sd[k].to(device=device))

    att17 = model.model.layers[17].self_attn

    def _pre(_mod, args):
        nonlocal cov_z17
        z = args[0]
        bsz, seq_len, _ = z.shape
        zh = z.view(bsz * seq_len, 16, 128).float()
        cov_z17 += torch.einsum("nhd,nhe->hde", zh, zh).double()

    handle = att17.o_proj.register_forward_pre_hook(_pre)
    try:
        for b0 in range(0, len(fw_ids_64), batch_size):
            b1 = min(b0 + batch_size, len(fw_ids_64))
            x = torch.from_numpy(fw_ids_64[b0:b1]).to(device=device, dtype=torch.long)
            _ = model.model(x)
            total += (b1 - b0) * int(fw_ids_64.shape[1])
    finally:
        handle.remove()
        for k in stage_keys:
            pmap[k].data.copy_(clean_sd[k].to(device=device))
    _assert_zero_hooks(model, context="after _collect_post_qk_l17_cov_z")
    return (cov_z17 / total).cpu().float()


# ---------------------------------------------------------------------------
# 6. End-to-End Closed-Form Patch Builder & Safetensors Exporter
# ---------------------------------------------------------------------------


def _verify_9tensor_patch(
    clean_sd: Mapping[str, torch.Tensor],
    patched_sd: Mapping[str, torch.Tensor],
) -> dict[str, Any]:
    modified: list[str] = []
    qk_checked = 0
    unchanged = 0
    for k in sorted(clean_sd.keys()):
        a = clean_sd[k].detach().cpu()
        b = patched_sd[k].detach().cpu()
        if a.shape != b.shape or a.dtype != b.dtype:
            raise AssertionError(f"Shape/dtype mismatch on {k}")
        if not bool(torch.isfinite(b).all().item()):
            raise AssertionError(f"Non-finite values produced on {k}")
        eq = bool(torch.equal(a, b))
        if _is_qk_norm_param(k):
            qk_checked += 1
            if not eq:
                raise AssertionError(f"REDLINE VIOLATION: QK-norm tensor modified: {k}")
            unchanged += 1
        elif eq:
            unchanged += 1
        else:
            if k not in BESPOKE_9_TENSOR_NAMES:
                raise AssertionError(f"REDLINE VIOLATION: out-of-scope tensor modified: {k}")
            modified.append(k)
    if modified != sorted(BESPOKE_9_TENSOR_NAMES):
        raise AssertionError(f"Expected exact 9 modified tensors, got {modified}")
    if qk_checked != 56:
        raise AssertionError(f"Expected 56 QK-norm tensors verified, got {qk_checked}")
    return {
        "ok": True,
        "num_modified_tensors": len(modified),
        "unchanged_tensors": unchanged,
        "qk_norm_verified_bit_exact": qk_checked,
        "qk_norm_max_abs_diff": 0.0,
        "modified_tensors": modified,
    }


@torch.inference_mode()
def build_fwcal_patch(
    *,
    base_ckpt: Path,
    fw_cal_npz: Path,
    output_safetensors: Path,
    rescsa_repo: Path | None = None,
    with_prot: bool = False,
    prot_npz: Path | None = None,
    device: str = "cuda",
    batch_size: int = 8,
    verify_base_sha256: bool = True,
) -> dict[str, Any]:
    """Run Algorithm 1 (`fwCalOnly` or optional `withProt`) and save a ``.safetensors`` patch."""
    torch.set_grad_enabled(False)
    ast_rep = assert_zero_gradient_files([Path(__file__).resolve()])
    _configure_deterministic_runtime(seed=0)

    actual_ckpt_sha = _sha256_file(base_ckpt)
    if verify_base_sha256 and actual_ckpt_sha.lower() != EXPECTED_BASE_CKPT_SHA256:
        raise ValueError(
            f"Base checkpoint SHA-256 mismatch: actual={actual_ckpt_sha} != {EXPECTED_BASE_CKPT_SHA256}"
        )

    with np.load(fw_cal_npz, allow_pickle=False) as z:
        fw_cal_ids = np.asarray(z["input_ids"], dtype=np.int64)
    if fw_cal_ids.ndim != 2 or fw_cal_ids.shape[0] < 64:
        raise ValueError(f"Expected 2D input_ids with >= 64 docs, got shape {fw_cal_ids.shape}")

    recipe = get_recipe_config(with_prot=with_prot)
    ops = recipe["operators"]

    t0 = time.perf_counter()
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    model = _load_rescsa_model(base_ckpt, rescsa_repo=rescsa_repo, device=device, dtype=torch.bfloat16)
    clean_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    t_rebuild0 = time.perf_counter()

    # Pass 1: FineWeb-Edu uncentered float64 second moments.
    fw_p1 = _collect_fw_pass1_stats(model, fw_cal_ids, device=device, batch_size=batch_size)

    # Optional withProt pass: protected-phase FIT second moments on L13, L17, L21.
    prot_cov_z: dict[int, torch.Tensor] | None = None
    if with_prot:
        if prot_npz is None:
            raise ValueError("--with-prot requires --prot-npz providing FIT protected-phase prompts.")
        with np.load(prot_npz, allow_pickle=False) as pz:
            p_toks = np.asarray(pz["token_ids"], dtype=np.int64)
            p_ph = (
                np.asarray(pz["phase_mod8"], dtype=np.int64)
                if "phase_mod8" in pz.files
                else np.asarray(pz["residues"], dtype=np.int64) % 8
            )
        prot_cov_z = _collect_fit_prot_cov_z(model, p_toks, p_ph, device=device, batch_size=64)

    # Stage A: L17 rank-2 common-mode QK attenuation + c_k RoPE band scaling.
    stage_a_sd = {k: v.clone() for k, v in clean_sd.items()}
    op17_qk = ops["L17_qk_common_mode"]
    apply_qk_common_mode_proj(
        stage_a_sd,
        layer=17,
        heads=op17_qk["heads"],
        cov_k_fw=fw_p1["cov_k_raw"][17],
        top_k=op17_qk["top_k"],
        eta_k=op17_qk["eta_k"],
        eta_q=op17_qk["eta_q"],
        ck_band_scales=op17_qk["ck_band_scales"],
        wq_band_scales=op17_qk["wq_band_scales"],
    )

    # Pass 2: Sequential post-QK L17 o_proj second moment on first 64 FineWeb-Edu docs.
    cov_z17_post_qk = _collect_post_qk_l17_cov_z(
        model,
        clean_sd,
        stage_a_sd,
        fw_cal_ids[: int(recipe["post_qk_l17_n_docs"])],
        device=device,
        batch_size=batch_size,
    )

    # Stage B: Exact sequential execution order (L13 c_k, L21 c_k, then L17, L13, L21, L24, L20 o_proj).
    patched_sd = {k: v.clone() for k, v in stage_a_sd.items()}

    for lay_key in ("L13_ck_rope", "L21_ck_rope"):
        cfg = ops[lay_key]
        lay = int(cfg["layer"])
        apply_ck_rope_band_reshape(
            patched_sd,
            lay,
            band_scales=cfg["band_scales"],
            cov_h_fw=fw_p1["cov_h"][lay],
            lam_fw_h=float(cfg["lam_fw_h"]),
        )

    op17_wo = ops["L17_wo_gain"]
    apply_wo_nullspace_gain(
        patched_sd,
        17,
        op17_wo["carrier_head_gains"],
        cov_z_fw=cov_z17_post_qk,
        lam_fw=float(op17_wo["carrier_lam_fw_post_qk"]),
        cov_z_prot=prot_cov_z[17] if prot_cov_z is not None else None,
        lam_prot=float(op17_wo["carrier_lam_prot"]),
    )
    apply_wo_nullspace_gain(
        patched_sd,
        17,
        op17_wo["saboteur_head_gains"],
        cov_z_fw=cov_z17_post_qk,
        lam_fw=float(op17_wo["saboteur_lam_fw_post_qk"]),
        cov_z_prot=None,
        lam_prot=0.0,
    )

    for lay_key in ("L13_wo_gain", "L21_wo_gain"):
        cfg = ops[lay_key]
        lay = int(cfg["layer"])
        apply_wo_nullspace_gain(
            patched_sd,
            lay,
            cfg["carrier_head_gains"],
            cov_z_fw=fw_p1["cov_z"][lay],
            lam_fw=float(cfg["carrier_lam_fw"]),
            cov_z_prot=prot_cov_z[lay] if prot_cov_z is not None else None,
            lam_prot=float(cfg["carrier_lam_prot"]),
        )
        apply_wo_nullspace_gain(
            patched_sd,
            lay,
            cfg["saboteur_head_gains"],
            cov_z_fw=fw_p1["cov_z"][lay],
            lam_fw=float(cfg["saboteur_lam_fw"]),
            cov_z_prot=None,
            lam_prot=0.0,
        )

    for lay_key in ("L24_wo_gain", "L20_wo_gain"):
        cfg = ops[lay_key]
        lay = int(cfg["layer"])
        apply_wo_nullspace_gain(
            patched_sd,
            lay,
            cfg["carrier_head_gains"],
            cov_z_fw=fw_p1["cov_z"][lay],
            lam_fw=float(cfg["carrier_lam_fw"]),
            cov_z_prot=None,
            lam_prot=0.0,
        )

    ver = _verify_9tensor_patch(clean_sd, patched_sd)
    patched_sd_sha = _state_dict_sha256(patched_sd)

    # Save ONLY the 9 patched tensors cleanly in .safetensors format (zero pickle).
    tensors_to_save = {k: patched_sd[k].detach().cpu().contiguous() for k in sorted(BESPOKE_9_TENSOR_NAMES)}
    patch_name = "c0_bespoke_withProt_9tensor" if with_prot else "c0_bespoke_fwCalOnly_9tensor"
    metadata = {
        "patch_name": patch_name,
        "patch_mode": "replace_bf16",
        "variant": recipe["variant"],
        "base_model_hub_id": "wsedoc/phase-sensitive-kv",
        "base_ckpt_file": "c0-1p75b/seed-42.pt",
        "base_ckpt_sha256": actual_ckpt_sha,
        "patched_state_dict_sha256": patched_sd_sha,
        "modified_tensor_count": str(len(tensors_to_save)),
        "license": "MIT",
        "author": "Xuyao Zhang",
        "repo_url": "https://github.com/xuyao-zhang/periodic-weak-spots-wsp",
    }
    output_safetensors.parent.mkdir(parents=True, exist_ok=True)
    safetensors_save_file(tensors_to_save, str(output_safetensors), metadata=metadata)
    patch_file_sha = _sha256_file(output_safetensors)

    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
        peak_vram_gib = float(torch.cuda.max_memory_allocated() / (1024.0**3))
    else:
        peak_vram_gib = 0.0

    rebuild_sec = time.perf_counter() - t_rebuild0
    total_sec = time.perf_counter() - t0
    expected_sd = EXPECTED_WITHPROT_SD_SHA256 if with_prot else EXPECTED_FWCAL_ONLY_SD_SHA256

    return {
        "ok": True,
        "patch_name": patch_name,
        "variant": recipe["variant"],
        "output_safetensors": str(output_safetensors),
        "patch_file_sha256": patch_file_sha,
        "base_ckpt_sha256": actual_ckpt_sha,
        "patched_state_dict_sha256": patched_sd_sha,
        "matches_paper_state_dict_sha256": patched_sd_sha == expected_sd,
        "verification": ver,
        "zero_gradient_ast_audit": ast_rep,
        "locked_recipe_rebuild_sec": round(rebuild_sec, 3),
        "cold_end_to_end_sec": round(total_sec, 3),
        "peak_vram_allocated_gib": round(peak_vram_gib, 3),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build the deterministic zero-gradient 9-tensor static weight patch "
            "(fwCalOnly primary or optional withProt) and export as .safetensors."
        )
    )
    parser.add_argument(
        "--base-ckpt",
        type=Path,
        default=None,
        help="Path to upstream ResCSA C0 checkpoint (c0-1p75b/seed-42.pt).",
    )
    parser.add_argument(
        "--fw-cal-npz",
        type=Path,
        default=None,
        help="Path to FineWeb-Edu calibration NPZ containing input_ids of shape (128, 2048).",
    )
    parser.add_argument(
        "--output-safetensors",
        type=Path,
        default=Path("c0_bespoke_fwCalOnly_9tensor.safetensors"),
        help="Destination .safetensors file path.",
    )
    parser.add_argument(
        "--rescsa-repo",
        type=Path,
        default=None,
        help="Optional path to local clone of ShengenWu/phase-sensitive-kv if rescsa is not pip-installed.",
    )
    parser.add_argument(
        "--with-prot",
        action="store_true",
        help="Enable optional side-by-side withProt variant (carrier-only lam_prot on L13/L17/L21).",
    )
    parser.add_argument(
        "--prot-npz",
        type=Path,
        default=None,
        help="Path to FIT protected-phase NPZ (token_ids, phase_mod8/residues) required when --with-prot is set.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Compute device (default: cuda if available else cpu).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Calibration forward batch size (default: 8).",
    )
    parser.add_argument(
        "--skip-base-sha-check",
        action="store_true",
        help="Skip asserting base checkpoint SHA-256 equals c0-1p75b/seed-42.pt.",
    )
    parser.add_argument(
        "--self-check-ast",
        action="store_true",
        help="Run built-in AST zero-gradient verification on this script and exit.",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=None,
        help="Optional path to save JSON build report.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_check_ast:
        rep = assert_zero_gradient_files([Path(__file__).resolve()])
        print(json.dumps(rep, indent=2))
        return 0

    if args.base_ckpt is None or args.fw_cal_npz is None:
        raise SystemExit("Error: --base-ckpt and --fw-cal-npz are required unless --self-check-ast is passed.")

    report = build_fwcal_patch(
        base_ckpt=args.base_ckpt,
        fw_cal_npz=args.fw_cal_npz,
        output_safetensors=args.output_safetensors,
        rescsa_repo=args.rescsa_repo,
        with_prot=args.with_prot,
        prot_npz=args.prot_npz,
        device=args.device,
        batch_size=args.batch_size,
        verify_base_sha256=not args.skip_base_sha_check,
    )
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
