"""Standalone zero-hook static weight-patch applier and bit-exact verifier.

Applies a pure ``.safetensors`` weight-space patch to a base ResCSA C0
checkpoint (``state_dict`` or ``torch.nn.Module``) with zero PyTorch runtime
hooks, enforcing strict parameter whitelisting, bit-exact QK-RMSNorm
preservation (56/56 tensors with 0.0 max absolute difference on 28-layer C0),
and cryptographic ``patched_state_dict_sha256`` verification.

Supported safetensors ``patch_mode`` metadata values:
  - ``replace_bf16`` (default): exact ``torch.bfloat16`` tensor replacement.
  - ``delta_fp64`` / ``delta_fp32``: exact float64 addition
    ``(W_clean.double() + delta.double()).to(torch.bfloat16)``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import re
import sys
import types
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import load_file as load_safetensors_file
from safetensors.torch import save_file as save_safetensors_file

# ---- 1. Strict Parameter Whitelist & Hook Definitions ----

_SELF_ATTN_PARAM_RE = re.compile(r"^model\.layers\.(\d+)\.self_attn\.(.+)$")

ALLOWED_SELF_ATTN_LEAF_NAMES: frozenset[str] = frozenset(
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

FORBIDDEN_NORM_LEAF_NAMES: frozenset[str] = frozenset(
    {
        "q_norm.weight",
        "k_norm.weight",
    }
)

HOOK_ATTR_NAMES: tuple[str, ...] = (
    "_forward_hooks",
    "_forward_pre_hooks",
    "_backward_hooks",
    "_backward_pre_hooks",
    "_full_backward_hooks",
    "_full_backward_pre_hooks",
)

SUPPORTED_PATCH_MODES: frozenset[str] = frozenset(
    {"replace_bf16", "replace", "delta_fp64", "delta_fp32"}
)


def is_whitelisted_param(name: str) -> bool:
    """Return True iff ``name`` is an editable ``self_attn`` tensor (never QK-norm)."""
    m = _SELF_ATTN_PARAM_RE.match(name)
    if m is None:
        return False
    leaf = m.group(2)
    if leaf in FORBIDDEN_NORM_LEAF_NAMES:
        return False
    return leaf in ALLOWED_SELF_ATTN_LEAF_NAMES


def is_qk_norm_param(name: str) -> bool:
    """Return True iff ``name`` is a per-layer ``q_norm.weight`` or ``k_norm.weight``."""
    m = _SELF_ATTN_PARAM_RE.match(name)
    return m is not None and m.group(2) in FORBIDDEN_NORM_LEAF_NAMES


# ---- 2. Hook & Cryptographic Hashing Utilities ----


def audit_model_hooks(model: nn.Module) -> dict[str, Any]:
    """Inspect every submodule in ``model`` for registered forward/backward hooks."""
    by_type = {attr: 0 for attr in HOOK_ATTR_NAMES}
    offending: list[dict[str, Any]] = []
    for mod_name, mod in model.named_modules():
        mod_counts: dict[str, int] = {}
        for attr in HOOK_ATTR_NAMES:
            n = len(getattr(mod, attr, {}))
            if n:
                by_type[attr] += n
                mod_counts[attr] = n
        if mod_counts:
            offending.append({"module": mod_name or "<root>", "hooks": mod_counts})
    total = sum(by_type.values())
    return {
        "total_hooks": int(total),
        "by_type": by_type,
        "offending_modules": offending,
        "ok": total == 0,
    }


def assert_zero_hooks(model: nn.Module, context: str = "") -> dict[str, Any]:
    """Assert that ``model`` has strictly zero forward/backward hooks."""
    report = audit_model_hooks(model)
    if not report["ok"]:
        tag = f" ({context})" if context else ""
        raise AssertionError(
            f"HOOK AUDIT VIOLATION{tag}: total_hooks={report['total_hooks']}, "
            f"offending={report['offending_modules'][:5]}"
        )
    return report


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Compute the SHA-256 hex digest of a file on disk."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"File not found: {p}")
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _tensor_raw_bytes(tensor: torch.Tensor) -> bytes:
    """Return contiguous raw little-endian bytes for a CPU tensor."""
    t = tensor.detach().cpu().contiguous()
    u8 = t.view(torch.uint8)
    try:
        return u8.numpy().tobytes()
    except Exception:
        # Pure-PyTorch fallback if NumPy is unavailable.
        cloned = u8.clone()
        return bytes(cloned.untyped_storage())


def compute_state_dict_sha256(state_dict: Mapping[str, torch.Tensor]) -> str:
    """Compute canonical bit-exact SHA-256 over sorted tensor keys, dtypes, shapes, and raw bytes."""
    h = hashlib.sha256()
    for k in sorted(state_dict.keys()):
        t = state_dict[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(b"|")
        h.update(str(t.dtype).encode("utf-8"))
        h.update(b"|")
        h.update(repr(tuple(t.shape)).encode("utf-8"))
        h.update(b"|")
        h.update(_tensor_raw_bytes(t))
    return h.hexdigest()


# ---- 3. Safetensors & Base Checkpoint Loaders ----


def read_patch_metadata(patch_path: str | Path) -> dict[str, str]:
    """Read string metadata embedded in a ``.safetensors`` file header."""
    p = Path(patch_path)
    if not p.is_file():
        raise FileNotFoundError(f"Patch file not found: {p}")
    if p.suffix.lower() != ".safetensors":
        raise ValueError(f"Only .safetensors patches are supported, got: {p.name}")
    with safe_open(str(p), framework="pt", device="cpu") as f:
        meta = f.metadata()
    return dict(meta) if meta is not None else {}


class _ExternalConfigPlaceholder:
    """Lightweight placeholder when unpickling upstream ResCSA config without rescsa installed."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._args = args
        self.__dict__.update(kwargs)

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, dict):
            self.__dict__.update(state)


def _make_rescsa_fallback_pickle_module() -> types.ModuleType:
    """Create a pickle module shim that safely stubs ``rescsa.*`` config classes."""
    shim = types.ModuleType("_rescsa_safe_pickle")
    shim.__dict__.update(pickle.__dict__)

    class _FallbackUnpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str) -> Any:
            if module == "rescsa" or module.startswith("rescsa."):
                return _ExternalConfigPlaceholder
            return super().find_class(module, name)

    shim.Unpickler = _FallbackUnpickler  # type: ignore[attr-defined]
    return shim


def load_base_checkpoint(
    base_ckpt: str | Path,
    *,
    target_dtype: torch.dtype = torch.bfloat16,
    expected_file_sha256: str | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any] | None, bool]:
    """Load a base checkpoint (``.pt`` or ``.safetensors``) into a CPU state dict.

    When ``expected_file_sha256`` is provided, the on-disk file digest is verified
    strictly before deserializing any ``.pt`` pickle payload.

    Returns ``(state_dict, wrapper_dict_or_none, used_config_fallback)`` where every
    tensor in ``state_dict`` is detached, CPU-resident, contiguous, and cast to
    ``target_dtype`` (default: ``torch.bfloat16``).
    """
    ckpt_path = Path(base_ckpt)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Base checkpoint not found: {ckpt_path}")

    if expected_file_sha256 is not None:
        actual_file_sha = sha256_file(ckpt_path)
        exp_norm = expected_file_sha256.strip().lower()
        if actual_file_sha.lower() != exp_norm:
            raise AssertionError(
                f"Base checkpoint SHA-256 mismatch: expected={exp_norm}, "
                f"actual={actual_file_sha}"
            )

    if ckpt_path.suffix.lower() == ".safetensors":
        raw_sd = load_safetensors_file(str(ckpt_path), device="cpu")
        sd = {k: v.detach().cpu().to(dtype=target_dtype).contiguous() for k, v in raw_sd.items()}
        return sd, None, False

    used_fallback = False
    try:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except ModuleNotFoundError as exc:
        if exc.name and (exc.name == "rescsa" or exc.name.startswith("rescsa.")):
            ck = torch.load(
                ckpt_path,
                map_location="cpu",
                weights_only=False,
                pickle_module=_make_rescsa_fallback_pickle_module(),
            )
            used_fallback = True
        else:
            raise

    if not isinstance(ck, Mapping):
        raise TypeError(f"Expected mapping in checkpoint {ckpt_path.name}, got {type(ck)!r}")

    if "model" in ck and isinstance(ck["model"], Mapping):
        raw_sd = ck["model"]
        wrapper: dict[str, Any] | None = dict(ck)
    elif "state_dict" in ck and isinstance(ck["state_dict"], Mapping):
        raw_sd = ck["state_dict"]
        wrapper = dict(ck)
    elif all(isinstance(v, torch.Tensor) for v in ck.values()):
        raw_sd = ck
        wrapper = None
    else:
        raise ValueError(
            f"Unrecognized checkpoint structure in {ckpt_path.name}; "
            "expected 'model', 'state_dict', or a flat tensor mapping."
        )

    sd = {k: v.detach().cpu().to(dtype=target_dtype).contiguous() for k, v in raw_sd.items()}
    return sd, wrapper, used_fallback


# ---- 4. Verification & Patch Application ----


def verify_patched_state_dict(
    clean_sd: Mapping[str, torch.Tensor],
    patched_sd: Mapping[str, torch.Tensor],
    *,
    expected_num_layers: int | None = 28,
    expected_sha256: str | None = None,
    allowed_param_names: Sequence[str] | None = None,
    model: nn.Module | None = None,
    raise_on_fail: bool = True,
) -> dict[str, Any]:
    """Verify static-patch invariants between ``clean_sd`` and ``patched_sd``.

    Checks enforced:
      1. Exact key set, shapes, and dtypes match; every patched tensor is finite.
      2. All per-layer ``q_norm.weight`` and ``k_norm.weight`` tensors (56/56 for
         28-layer C0) are bit-exact unchanged (``torch.equal == True``, ``0.0`` diff).
      3. Only whitelisted ``model.layers.*.self_attn.*`` weights/gates are modified
         (and within ``allowed_param_names`` if provided).
      4. Zero PyTorch forward/backward hooks (checked directly on ``model`` when
         passed; otherwise pure static state-dict replacement semantics).
      5. ``patched_state_dict_sha256`` matches ``expected_sha256`` when provided.
    """
    violations: list[dict[str, Any]] = []

    if set(clean_sd.keys()) != set(patched_sd.keys()):
        missing = sorted(set(clean_sd.keys()) - set(patched_sd.keys()))
        extra = sorted(set(patched_sd.keys()) - set(clean_sd.keys()))
        violations.append(
            {"rule": "key_mismatch", "missing": missing[:10], "extra": extra[:10]}
        )

    allowed_scope = set(allowed_param_names) if allowed_param_names is not None else None
    common_keys = sorted(set(clean_sd.keys()) & set(patched_sd.keys()))
    qk_norm_checked: list[str] = []
    modified_details: dict[str, dict[str, Any]] = {}
    unchanged_count = 0

    for k in common_keys:
        a = clean_sd[k].detach().cpu()
        b = patched_sd[k].detach().cpu()
        if a.shape != b.shape or a.dtype != b.dtype:
            violations.append(
                {
                    "rule": "shape_or_dtype_mismatch",
                    "param": k,
                    "clean": [list(a.shape), str(a.dtype)],
                    "patched": [list(b.shape), str(b.dtype)],
                }
            )
            continue
        if not bool(torch.isfinite(b).all().item()):
            violations.append({"rule": "non_finite_tensor", "param": k})
            continue

        bit_exact = bool(torch.equal(a, b))
        if is_qk_norm_param(k):
            qk_norm_checked.append(k)
            if not bit_exact:
                max_diff = float((a.float() - b.float()).abs().max().item())
                violations.append(
                    {
                        "rule": "qk_norm_modified",
                        "param": k,
                        "max_abs_diff": max_diff,
                    }
                )
            else:
                unchanged_count += 1
            continue

        if bit_exact:
            unchanged_count += 1
            continue

        diff = b.double() - a.double()
        max_diff = float(diff.abs().max().item())
        l2_diff = float(diff.norm().item())
        base_l2 = float(a.double().norm().item())
        rel_l2 = l2_diff / max(base_l2, 1e-12)

        if not is_whitelisted_param(k):
            violations.append(
                {
                    "rule": "forbidden_param_modified",
                    "param": k,
                    "max_abs_diff": max_diff,
                    "l2_diff": l2_diff,
                }
            )
        elif allowed_scope is not None and k not in allowed_scope:
            violations.append(
                {
                    "rule": "out_of_scope_param_modified",
                    "param": k,
                    "max_abs_diff": max_diff,
                    "l2_diff": l2_diff,
                }
            )
        else:
            modified_details[k] = {
                "shape": list(b.shape),
                "dtype": str(b.dtype),
                "numel": int(b.numel()),
                "max_abs_diff": max_diff,
                "l2_diff": l2_diff,
                "rel_l2_diff": rel_l2,
            }

    if expected_num_layers is not None and expected_num_layers > 0:
        expected_qk = 2 * int(expected_num_layers)
        if len(qk_norm_checked) != expected_qk:
            violations.append(
                {
                    "rule": "qk_norm_count_mismatch",
                    "expected": expected_qk,
                    "actual": len(qk_norm_checked),
                }
            )

    if model is not None:
        hook_report = audit_model_hooks(model)
        total_hooks = hook_report["total_hooks"]
        hooks_mode = "module_hook_audit"
        if not hook_report["ok"]:
            violations.append(
                {
                    "rule": "runtime_hooks_detected",
                    "total_hooks": total_hooks,
                    "offending_modules": hook_report["offending_modules"][:5],
                }
            )
    else:
        total_hooks = 0
        hooks_mode = "pure_state_dict_static_replacement"

    patched_sha = compute_state_dict_sha256(patched_sd)
    sha_match: bool | None = None
    if expected_sha256 is not None:
        exp_norm = expected_sha256.strip().lower()
        sha_match = patched_sha.lower() == exp_norm
        if not sha_match:
            violations.append(
                {
                    "rule": "patched_state_dict_sha256_mismatch",
                    "expected": exp_norm,
                    "actual": patched_sha,
                }
            )

    qk_norm_max_diff = (
        0.0
        if not any(v["rule"] == "qk_norm_modified" for v in violations)
        else max(v["max_abs_diff"] for v in violations if v["rule"] == "qk_norm_modified")
    )

    ok = len(violations) == 0
    report: dict[str, Any] = {
        "ok": ok,
        "total_tensors_checked": len(common_keys),
        "num_modified_tensors": len(modified_details),
        "num_unchanged_tensors": unchanged_count,
        "qk_norm_tensors_verified": len(qk_norm_checked),
        "qk_norm_max_abs_diff": qk_norm_max_diff,
        "total_hooks": total_hooks,
        "runtime_hooks_mode": hooks_mode,
        "patched_state_dict_sha256": patched_sha,
        "expected_state_dict_sha256": expected_sha256.strip().lower()
        if expected_sha256 is not None
        else None,
        "state_dict_sha256_match": sha_match,
        "modified_tensors": sorted(modified_details.keys()),
        "modified_details": modified_details,
        "violations": violations,
    }
    if raise_on_fail and not ok:
        raise AssertionError(
            f"STATIC PATCH VERIFICATION FAILED ({len(violations)} issues): {violations[:5]}"
        )
    return report


@torch.no_grad()
def apply_safetensors_patch(
    target: nn.Module | Mapping[str, torch.Tensor],
    patch_path: str | Path,
    *,
    target_dtype: torch.dtype = torch.bfloat16,
    expected_sha256: str | None = None,
    expected_num_layers: int | None = 28,
    verify: bool = True,
    strict_metadata_sha256: bool = True,
) -> tuple[nn.Module | dict[str, torch.Tensor], dict[str, Any]]:
    """Apply a ``.safetensors`` patch to a model (in-place) or a state dict (new dict).

    Parameters
    ----------
    target:
        Either a ``torch.nn.Module`` (edited in-place with zero hooks) or a
        ``Mapping[str, torch.Tensor]`` state dict (copied into a new dict).
    patch_path:
        Path to the ``.safetensors`` patch file.
    target_dtype:
        Working weight dtype for state-dict application (default ``torch.bfloat16``).
    expected_sha256:
        Optional expected 64-hex ``patched_state_dict_sha256``. When omitted and
        ``strict_metadata_sha256=True``, the SHA-256 recorded in the safetensors
        header metadata (if present) is asserted automatically.
    expected_num_layers:
        Expected transformer layer count for QK-norm invariance checks (default ``28``;
        pass ``None`` or ``0`` to skip count assertion).
    verify:
        Run full redline, QK-norm, hook, and SHA-256 verification after patching.
    strict_metadata_sha256:
        Enforce ``patched_state_dict_sha256`` from patch metadata when present.
    """
    p = Path(patch_path)
    meta = read_patch_metadata(p)
    patch_mode = meta.get("patch_mode", "replace_bf16").strip()
    if patch_mode not in SUPPORTED_PATCH_MODES:
        raise ValueError(
            f"Unsupported patch_mode={patch_mode!r} in {p.name}; "
            f"supported modes: {sorted(SUPPORTED_PATCH_MODES)}"
        )

    patch_tensors = load_safetensors_file(str(p), device="cpu")
    if not patch_tensors:
        raise ValueError(f"Patch file contains zero tensors: {p.name}")

    meta_sha = meta.get("patched_state_dict_sha256")
    effective_expected_sha = expected_sha256
    if effective_expected_sha is None and strict_metadata_sha256 and meta_sha:
        effective_expected_sha = meta_sha
    elif (
        effective_expected_sha is not None
        and strict_metadata_sha256
        and meta_sha
        and effective_expected_sha.strip().lower() != meta_sha.strip().lower()
    ):
        raise ValueError(
            f"Explicit expected_sha256 ({effective_expected_sha}) disagrees with "
            f"safetensors metadata patched_state_dict_sha256 ({meta_sha})."
        )

    is_module = isinstance(target, nn.Module)
    if is_module:
        assert_zero_hooks(target, context="before apply_safetensors_patch")
        clean_sd = {
            k: v.detach().cpu().to(dtype=target_dtype).contiguous().clone()
            for k, v in target.state_dict().items()
        }
        param_map = dict(target.named_parameters())
        for k in sorted(patch_tensors.keys()):
            if not is_whitelisted_param(k):
                raise AssertionError(
                    f"REDLINE VIOLATION: patch attempted to edit non-whitelisted parameter {k!r}"
                )
            if k not in param_map:
                raise KeyError(f"Patch tensor {k!r} not found in target model parameters")
            tensor = patch_tensors[k]
            param = param_map[k]
            if tuple(tensor.shape) != tuple(param.shape):
                raise ValueError(
                    f"Shape mismatch on {k!r}: patch={tuple(tensor.shape)} vs model={tuple(param.shape)}"
                )
            if not bool(torch.isfinite(tensor).all().item()):
                raise ValueError(f"Non-finite values in patch tensor {k!r}")

            if patch_mode in ("replace_bf16", "replace"):
                new_val = tensor.to(device=param.device, dtype=target_dtype)
            else:
                base_val = param.data.to(dtype=target_dtype)
                new_val = (
                    base_val.double() + tensor.to(device=param.device, dtype=torch.float64)
                ).to(dtype=target_dtype)
            if not bool(torch.isfinite(new_val).all().item()):
                raise ValueError(f"Non-finite reconstructed tensor on {k!r}")
            param.data.copy_(new_val.to(dtype=param.dtype))
            param.requires_grad_(False)

        for param in target.parameters():
            param.requires_grad_(False)

        assert_zero_hooks(target, context="after apply_safetensors_patch")
        patched_sd = {
            k: v.detach().cpu().to(dtype=target_dtype).contiguous()
            for k, v in target.state_dict().items()
        }
        result_obj: nn.Module | dict[str, torch.Tensor] = target
        model_for_audit: nn.Module | None = target
    else:
        clean_sd = {
            k: v.detach().cpu().to(dtype=target_dtype).contiguous()
            for k, v in target.items()
        }
        patched_sd = {k: v.clone() for k, v in clean_sd.items()}
        for k in sorted(patch_tensors.keys()):
            if not is_whitelisted_param(k):
                raise AssertionError(
                    f"REDLINE VIOLATION: patch attempted to edit non-whitelisted parameter {k!r}"
                )
            if k not in patched_sd:
                raise KeyError(f"Patch tensor {k!r} not found in base state_dict")
            tensor = patch_tensors[k]
            base_t = patched_sd[k]
            if tuple(tensor.shape) != tuple(base_t.shape):
                raise ValueError(
                    f"Shape mismatch on {k!r}: patch={tuple(tensor.shape)} vs base={tuple(base_t.shape)}"
                )
            if not bool(torch.isfinite(tensor).all().item()):
                raise ValueError(f"Non-finite values in patch tensor {k!r}")

            if patch_mode in ("replace_bf16", "replace"):
                new_val = tensor.detach().cpu().to(dtype=target_dtype).contiguous()
            else:
                new_val = (base_t.double() + tensor.detach().cpu().double()).to(
                    dtype=target_dtype
                ).contiguous()
            if not bool(torch.isfinite(new_val).all().item()):
                raise ValueError(f"Non-finite reconstructed tensor on {k!r}")
            patched_sd[k] = new_val
        result_obj = patched_sd
        model_for_audit = None

    if verify:
        report = verify_patched_state_dict(
            clean_sd,
            patched_sd,
            expected_num_layers=expected_num_layers,
            expected_sha256=effective_expected_sha,
            model=model_for_audit,
            raise_on_fail=True,
        )
    else:
        report = {
            "ok": True,
            "total_tensors_checked": len(patched_sd),
            "num_modified_tensors": len(patch_tensors),
            "num_unchanged_tensors": len(patched_sd) - len(patch_tensors),
            "total_hooks": 0,
            "patched_state_dict_sha256": compute_state_dict_sha256(patched_sd),
            "modified_tensors": sorted(patch_tensors.keys()),
        }

    report["patch_file"] = p.name
    report["patch_mode"] = patch_mode
    report["patch_metadata"] = meta
    return result_obj, report


# ---- 5. CLI Entry Point ----


def _parse_dtype(name: str) -> torch.dtype:
    table = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    key = name.strip().lower()
    if key not in table:
        raise argparse.ArgumentTypeError(
            f"Unsupported dtype {name!r}; choose from {sorted(table.keys())}"
        )
    return table[key]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="apply_patch.py",
        description=(
            "Apply and bit-exactly verify a static .safetensors weight patch on a "
            "base ResCSA C0 checkpoint (0 runtime hooks, 56/56 QK-norm bit-exact)."
        ),
    )
    parser.add_argument(
        "--base-ckpt",
        type=Path,
        required=True,
        help="Path to base checkpoint (.pt or .safetensors, e.g. seed-42.pt).",
    )
    parser.add_argument(
        "--patch-path",
        type=Path,
        required=True,
        help="Path to static .safetensors patch file.",
    )
    parser.add_argument(
        "--output-ckpt",
        type=Path,
        default=None,
        help=(
            "Optional output path for the patched checkpoint (.safetensors recommended, "
            "or .pt). Ignored when --verify-only is set."
        ),
    )
    parser.add_argument(
        "--expected-sha256",
        type=str,
        default=None,
        help=(
            "Optional expected 64-hex patched_state_dict_sha256. Defaults to verifying "
            "the hash recorded in the .safetensors metadata if present."
        ),
    )
    parser.add_argument(
        "--expected-base-sha256",
        type=str,
        default=None,
        help="Optional expected SHA-256 of the base checkpoint file on disk.",
    )
    parser.add_argument(
        "--check-base-file-sha256",
        action="store_true",
        help=(
            "Hash the base checkpoint file on disk and assert it matches "
            "--expected-base-sha256 or the patch metadata base_ckpt_sha256."
        ),
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify patch application and checksums without writing an output file.",
    )
    parser.add_argument(
        "--dtype",
        type=_parse_dtype,
        default=torch.bfloat16,
        help="Target state-dict dtype for application and hashing (default: bfloat16).",
    )
    parser.add_argument(
        "--expected-num-layers",
        type=int,
        default=28,
        help="Expected transformer layer count for QK-norm invariance check (0 disables).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write the JSON verification report.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Print compact JSON output only.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    meta = read_patch_metadata(args.patch_path)
    base_file_sha: str | None = None
    expected_base = args.expected_base_sha256
    if args.check_base_file_sha256 and expected_base is None:
        expected_base = meta.get("base_ckpt_sha256")
        if not expected_base:
            raise ValueError(
                "--check-base-file-sha256 requested, but neither --expected-base-sha256 "
                "nor patch metadata 'base_ckpt_sha256' is present."
            )
    if args.check_base_file_sha256 or expected_base is not None:
        base_file_sha = sha256_file(args.base_ckpt)
        if expected_base is not None and base_file_sha.lower() != expected_base.strip().lower():
            raise AssertionError(
                f"Base checkpoint SHA-256 mismatch: expected={expected_base.strip().lower()}, "
                f"actual={base_file_sha}"
            )

    clean_sd, wrapper, used_fallback = load_base_checkpoint(
        args.base_ckpt,
        target_dtype=args.dtype,
    )
    base_sd_sha = compute_state_dict_sha256(clean_sd)

    patched_sd, report = apply_safetensors_patch(
        clean_sd,
        args.patch_path,
        target_dtype=args.dtype,
        expected_sha256=args.expected_sha256,
        expected_num_layers=args.expected_num_layers if args.expected_num_layers > 0 else None,
        verify=True,
        strict_metadata_sha256=True,
    )
    assert isinstance(patched_sd, dict)

    report["base_state_dict_sha256"] = base_sd_sha
    report["patch_file_sha256"] = sha256_file(args.patch_path)
    if base_file_sha is not None:
        report["base_ckpt_file_sha256"] = base_file_sha

    if not args.verify_only and args.output_ckpt is not None:
        out_path = Path(args.output_ckpt)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.suffix.lower() == ".safetensors":
            out_meta = {
                "patch_name": meta.get("patch_name", args.patch_path.stem),
                "patch_mode": "full_patched_state_dict",
                "base_model_hub_id": meta.get("base_model_hub_id", "wsedoc/phase-sensitive-kv"),
                "base_ckpt_file": meta.get("base_ckpt_file", "c0-1p75b/seed-42.pt"),
                "base_ckpt_sha256": meta.get("base_ckpt_sha256", base_file_sha or ""),
                "patched_state_dict_sha256": report["patched_state_dict_sha256"],
                "modified_tensor_count": str(report["num_modified_tensors"]),
                "license": meta.get("license", "MIT"),
            }
            save_safetensors_file(patched_sd, str(out_path), metadata=out_meta)
        else:
            if used_fallback:
                raise RuntimeError(
                    "Cannot re-serialize a .pt checkpoint with ResCSAConfig when the "
                    "upstream 'rescsa' package is not installed. Either install "
                    "'phase-sensitive-kv' or save to a .safetensors --output-ckpt path."
                )
            if wrapper is not None:
                out_obj = dict(wrapper)
                if "model" in out_obj:
                    out_obj["model"] = patched_sd
                else:
                    out_obj["state_dict"] = patched_sd
            else:
                out_obj = patched_sd
            torch.save(out_obj, out_path)
        report["output_ckpt_written"] = out_path.name
        report["output_ckpt_sha256"] = sha256_file(out_path)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.quiet:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"[PASS] {report['patch_file']} | mode={report['patch_mode']} | "
            f"modified={report['num_modified_tensors']} | "
            f"unchanged={report['num_unchanged_tensors']} | "
            f"qk_norm={report['qk_norm_tensors_verified']} (max_diff={report['qk_norm_max_abs_diff']}) | "
            f"hooks={report['total_hooks']}"
        )
        print(f"       patched_state_dict_sha256 = {report['patched_state_dict_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
