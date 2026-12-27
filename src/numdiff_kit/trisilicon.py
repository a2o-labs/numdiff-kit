# Copyright 2026 The numdiff-kit Authors
# SPDX-License-Identifier: Apache-2.0

"""Three-vendor (CUDA / ROCm / Apple Metal) 0-ULP comparator, fault injector, and reporter."""

from __future__ import annotations

import hashlib
import importlib.resources
import json
import os
import re
import struct
from typing import Any, Mapping

from .artifacts import CANONICAL_DTYPES, RawTensor, load_artifact
from .bitexact import diff_raw_tensors, raw_tensor_sha16
from .fingerprint import validate_fingerprint_allowlist

TRISILICON_SCHEMA_VERSION = "numdiff-kit.trisilicon.v1"
PLANT_FAULT_MODES: tuple[str, ...] = ("none", "flip_1bit", "neg_zero", "swap_tensor")
_PAIR_ORDER: tuple[tuple[str, str, str], ...] = (
    ("cuda_vs_rocm", "cuda", "rocm"),
    ("cuda_vs_metal", "cuda", "metal"),
    ("rocm_vs_metal", "rocm", "metal"),
)
_FLOAT_DTYPES = frozenset({"float32", "bfloat16", "float16"})
_HOST_PATH_RE = re.compile(r"(?:/[A-Za-z0-9._-]+){2,}|[A-Za-z]:\\[A-Za-z0-9._\\-]+")


def load_trisilicon_schema() -> dict[str, Any]:
    """Load the packaged `trisilicon.v1.schema.json` specification."""
    res = importlib.resources.files("numdiff_kit.schema").joinpath("trisilicon.v1.schema.json")
    return json.loads(res.read_text(encoding="utf-8"))


def _matches_type(val: Any, expected_type: str) -> bool:
    if expected_type == "null":
        return val is None
    if expected_type == "boolean":
        return isinstance(val, bool)
    if expected_type == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if expected_type == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if expected_type == "string":
        return isinstance(val, str)
    if expected_type == "array":
        return isinstance(val, list)
    if expected_type == "object":
        return isinstance(val, dict)
    raise ValueError(f"Unsupported schema type: {expected_type!r}")


def _validate_node(val: Any, schema: Mapping[str, Any], root: Mapping[str, Any], path: str) -> None:
    if "$ref" in schema:
        ref = schema["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/$defs/"):
            raise ValueError(f"Unsupported $ref {ref!r} at {path}")
        def_name = ref[len("#/$defs/") :]
        target = root["$defs"][def_name]
        _validate_node(val, target, root, path)
        return

    if "type" in schema:
        t = schema["type"]
        allowed = [t] if isinstance(t, str) else list(t)
        if not any(_matches_type(val, opt) for opt in allowed):
            raise ValueError(f"Schema type mismatch at {path}: expected {allowed}, got {type(val).__name__}")

    if val is None:
        return

    if "const" in schema and val != schema["const"]:
        raise ValueError(f"Schema const mismatch at {path}: expected {schema['const']!r}, got {val!r}")

    if "enum" in schema and val not in schema["enum"]:
        raise ValueError(f"Schema enum mismatch at {path}: {val!r} not in {schema['enum']!r}")

    if "pattern" in schema and isinstance(val, str):
        if re.search(schema["pattern"], val) is None:
            raise ValueError(f"Schema pattern mismatch at {path}: {val!r}")

    if "minimum" in schema and isinstance(val, (int, float)) and not isinstance(val, bool):
        if val < schema["minimum"]:
            raise ValueError(f"Schema minimum violation at {path}: {val} < {schema['minimum']}")

    if isinstance(val, dict):
        props = schema.get("properties", {})
        if schema.get("additionalProperties", True) is False:
            extra = set(val.keys()) - set(props.keys())
            if extra:
                raise ValueError(f"Unexpected extra keys at {path}: {sorted(extra)}")
        for req in schema.get("required", ()):
            if req not in val:
                raise ValueError(f"Missing required key at {path}: {req!r}")
        for k, v in val.items():
            if k in props:
                _validate_node(v, props[k], root, f"{path}.{k}")

    if isinstance(val, list) and "items" in schema:
        item_schema = schema["items"]
        for idx, item in enumerate(val):
            _validate_node(item, item_schema, root, f"{path}[{idx}]")


def validate_trisilicon_schema(doc: Mapping[str, Any]) -> None:
    """Validate a TriSilicon report document against `trisilicon.v1.schema.json`."""
    schema = load_trisilicon_schema()
    _validate_node(dict(doc) if isinstance(doc, Mapping) else doc, schema, schema, "$")


def _file_sha256(path: str) -> str | None:
    if not path or not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sanitize_error(msg: str) -> str:
    return _HOST_PATH_RE.sub("<path>", msg)[:300]


def _load_fingerprint_file(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    validate_fingerprint_allowlist(data, require_all_current_keys=False)
    return dict(data)


def _evaluate_compliance(envs: Mapping[str, dict[str, Any] | None]) -> tuple[dict[str, Any], list[str]]:
    warnings: list[str] = []
    expected_backends = {
        "cuda": ("cuda",),
        "rocm": ("rocm",),
        "metal": ("metal_mlx", "mps"),
    }
    vendor_alignment: dict[str, str] = {}
    for slot, allowed in expected_backends.items():
        env = envs.get(slot)
        if env is None:
            vendor_alignment[slot] = "unverified"
            continue
        backend = env.get("runtime", {}).get("backend")
        if backend in allowed:
            vendor_alignment[slot] = "aligned"
        elif backend is None:
            vendor_alignment[slot] = "unverified"
        else:
            vendor_alignment[slot] = "mismatch"
            warnings.append(f"vendor_alignment:{slot}:unexpected_backend:{backend}")

    metal_env = envs.get("metal")
    if metal_env is None:
        metal_safe_math = "unverified"
    else:
        rt = metal_env.get("runtime", {})
        mm = rt.get("metal_math_mode")
        fp_fn = rt.get("metal_fp_functions")
        if mm == "safe" and fp_fn == "precise":
            metal_safe_math = "verified"
        elif mm in ("fast", "relaxed") or fp_fn == "fast":
            metal_safe_math = "non_compliant"
            warnings.append(f"metal_safe_math:non_compliant:math_mode={mm}:fp_functions={fp_fn}")
        else:
            metal_safe_math = "unverified"

    return (
        {
            "vendor_alignment": vendor_alignment,
            "metal_safe_math": metal_safe_math,
            "warnings": warnings,
        },
        warnings,
    )


def _compare_pair(
    pair_name: str,
    left: Mapping[str, RawTensor],
    right: Mapping[str, RawTensor],
    max_ulp: int,
    max_bit_flips: int,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    keys_l = set(left.keys())
    keys_r = set(right.keys())
    struct_issues: list[str] = []
    for k in sorted(keys_l - keys_r):
        struct_issues.append(f"missing_in_right:{k}")
    for k in sorted(keys_r - keys_l):
        struct_issues.append(f"missing_in_left:{k}")

    common = sorted(keys_l & keys_r)
    tensors_compared = 0
    tensors_differing = 0
    total_diff_elems = 0
    total_diff_bits = 0
    pair_max_ulp = 0
    signed_zero_total = 0
    nan_payload_total = 0
    all_equal = not struct_issues
    first_div: dict[str, Any] | None = None

    if struct_issues:
        first_div = {
            "pair": pair_name,
            "tensor": struct_issues[0],
            "dtype": None,
            "element_index": None,
            "bits_a_hex": None,
            "bits_b_hex": None,
            "xor_hex": None,
            "differing_bits": 0,
            "max_ulp": 0,
        }

    for name in common:
        ta = left[name]
        tb = right[name]
        if ta.dtype != tb.dtype:
            struct_issues.append(f"dtype_mismatch:{name}:{ta.dtype}_vs_{tb.dtype}")
            all_equal = False
            if first_div is None:
                first_div = {
                    "pair": pair_name,
                    "tensor": name,
                    "dtype": f"{ta.dtype}_vs_{tb.dtype}",
                    "element_index": None,
                    "bits_a_hex": None,
                    "bits_b_hex": None,
                    "xor_hex": None,
                    "differing_bits": 0,
                    "max_ulp": 0,
                }
            continue
        if ta.shape != tb.shape:
            struct_issues.append(f"shape_mismatch:{name}:{ta.shape}_vs_{tb.shape}")
            all_equal = False
            if first_div is None:
                first_div = {
                    "pair": pair_name,
                    "tensor": name,
                    "dtype": ta.dtype,
                    "element_index": None,
                    "bits_a_hex": None,
                    "bits_b_hex": None,
                    "xor_hex": None,
                    "differing_bits": 0,
                    "max_ulp": 0,
                }
            continue

        tensors_compared += 1
        d = diff_raw_tensors(ta, tb)
        if not d["raw_bitwise_equal"]:
            all_equal = False
            tensors_differing += 1
            total_diff_elems += int(d["differing_elements"])
            total_diff_bits += int(d["differing_bits"])
            signed_zero_total += int(d["signed_zero_mismatches"])
            nan_payload_total += int(d["nan_payload_mismatches"])
            if int(d["max_ulp"]) > pair_max_ulp:
                pair_max_ulp = int(d["max_ulp"])
            if first_div is None:
                fm = d["first_bit_mismatch"] or {}
                first_div = {
                    "pair": pair_name,
                    "tensor": name,
                    "dtype": d["dtype"],
                    "element_index": fm.get("element_index"),
                    "bits_a_hex": fm.get("bits_a_hex"),
                    "bits_b_hex": fm.get("bits_b_hex"),
                    "xor_hex": fm.get("xor_hex"),
                    "differing_bits": int(d["differing_bits"]),
                    "max_ulp": int(d["max_ulp"]),
                }

    # [BG-NDK-1]: Any unmatched NaN pair forces within_threshold=False regardless of max_ulp/max_bit_flips.
    within = (
        not struct_issues
        and nan_payload_total == 0
        and pair_max_ulp <= max_ulp
        and total_diff_bits <= max_bit_flips
    )
    summary = {
        "all_bitwise_equal": bool(all_equal),
        "tensors_compared": tensors_compared,
        "tensors_differing": tensors_differing,
        "total_differing_elements": total_diff_elems,
        "total_differing_bits": total_diff_bits,
        "max_ulp": pair_max_ulp,
        "signed_zero_mismatches": signed_zero_total,
        "nan_payload_mismatches": nan_payload_total,
        "structure_mismatch": struct_issues,
        "within_threshold": bool(within),
    }
    return summary, first_div


def _evaluate_all(
    cuda_t: Mapping[str, RawTensor],
    rocm_t: Mapping[str, RawTensor],
    metal_t: Mapping[str, RawTensor],
    max_ulp: int,
    max_bit_flips: int,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], dict[str, Any] | None, bool]:
    bundles = {"cuda": cuda_t, "rocm": rocm_t, "metal": metal_t}
    pairs: dict[str, dict[str, Any]] = {}
    first_div: dict[str, Any] | None = None
    all_within = True
    for pair_name, lk, rk in _PAIR_ORDER:
        summary, pdiv = _compare_pair(pair_name, bundles[lk], bundles[rk], max_ulp, max_bit_flips)
        pairs[pair_name] = summary
        if not summary["within_threshold"]:
            all_within = False
        if first_div is None and pdiv is not None:
            first_div = pdiv

    all_keys = sorted(set(cuda_t.keys()) | set(rocm_t.keys()) | set(metal_t.keys()))
    matrix: list[dict[str, Any]] = []
    for name in all_keys:
        tc = cuda_t.get(name)
        tr = rocm_t.get(name)
        tm = metal_t.get(name)
        ref = tc or tr or tm
        assert ref is not None
        sc = raw_tensor_sha16(tc) if tc is not None else None
        sr = raw_tensor_sha16(tr) if tr is not None else None
        sm = raw_tensor_sha16(tm) if tm is not None else None
        same_meta = (
            tc is not None
            and tr is not None
            and tm is not None
            and tc.dtype == tr.dtype == tm.dtype
            and tc.shape == tr.shape == tm.shape
        )
        bitexact = bool(same_meta and sc == sr == sm and tc.raw_bytes == tr.raw_bytes == tm.raw_bytes)
        matrix.append(
            {
                "name": name,
                "dtype": ref.dtype,
                "shape": list(ref.shape),
                "cuda_sha16": sc,
                "rocm_sha16": sr,
                "metal_sha16": sm,
                "trisilicon_bitexact": bitexact,
            }
        )
    return pairs, matrix, first_div, all_within


def _set_element_zero(rt: RawTensor, neg: bool) -> RawTensor:
    if rt.dtype == "float32":
        bits = 0x80000000 if neg else 0x00000000
        prefix = struct.pack("<I", bits)
    elif rt.dtype in ("bfloat16", "float16"):
        bits = 0x8000 if neg else 0x0000
        prefix = struct.pack("<H", bits)
    else:
        raise ValueError(f"Expected float tensor for neg_zero fault, got {rt.dtype!r}")
    return RawTensor(
        name=rt.name,
        dtype=rt.dtype,
        shape=rt.shape,
        raw_bytes=prefix + rt.raw_bytes[len(prefix) :],
    )


def _is_pos_zero_elem0(rt: RawTensor) -> bool:
    if rt.dtype == "float32":
        return struct.unpack("<I", rt.raw_bytes[:4])[0] == 0x00000000
    if rt.dtype in ("bfloat16", "float16"):
        return struct.unpack("<H", rt.raw_bytes[:2])[0] == 0x0000
    return False


def _inject_fault(
    mode: str,
    cuda_t: dict[str, RawTensor],
    rocm_t: dict[str, RawTensor],
    metal_t: dict[str, RawTensor],
) -> None:
    if mode == "flip_1bit":
        for name in sorted(metal_t.keys()):
            rt = metal_t[name]
            if rt.nbytes > 0:
                buf = bytearray(rt.raw_bytes)
                buf[0] ^= 0x01
                metal_t[name] = RawTensor(name=rt.name, dtype=rt.dtype, shape=rt.shape, raw_bytes=bytes(buf))
                return
        raise ValueError("Cannot inject flip_1bit: no non-empty metal tensor found")

    if mode == "neg_zero":
        for name in sorted(metal_t.keys()):
            rt = metal_t[name]
            if rt.dtype in _FLOAT_DTYPES and rt.numel > 0:
                if not _is_pos_zero_elem0(rt):
                    if name in cuda_t and cuda_t[name].dtype == rt.dtype and cuda_t[name].numel > 0:
                        cuda_t[name] = _set_element_zero(cuda_t[name], neg=False)
                    if name in rocm_t and rocm_t[name].dtype == rt.dtype and rocm_t[name].numel > 0:
                        rocm_t[name] = _set_element_zero(rocm_t[name], neg=False)
                metal_t[name] = _set_element_zero(rt, neg=True)
                return
        raise ValueError("Cannot inject neg_zero: no non-empty float tensor found in metal artifact")

    if mode == "swap_tensor":
        names = sorted(metal_t.keys())
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a = metal_t[names[i]]
                b = metal_t[names[j]]
                if a.dtype == b.dtype and a.shape == b.shape and a.raw_bytes != b.raw_bytes:
                    metal_t[names[i]] = RawTensor(name=a.name, dtype=a.dtype, shape=a.shape, raw_bytes=b.raw_bytes)
                    metal_t[names[j]] = RawTensor(name=b.name, dtype=b.dtype, shape=b.shape, raw_bytes=a.raw_bytes)
                    return
        for name in names:
            rt = metal_t[name]
            if rt.numel < 2:
                continue
            itemsize = CANONICAL_DTYPES[rt.dtype][0]
            elems = [rt.raw_bytes[k * itemsize : (k + 1) * itemsize] for k in range(rt.numel)]
            first = elems[0]
            for k in range(1, len(elems)):
                if elems[k] != first:
                    elems[0], elems[k] = elems[k], elems[0]
                    metal_t[name] = RawTensor(
                        name=rt.name,
                        dtype=rt.dtype,
                        shape=rt.shape,
                        raw_bytes=b"".join(elems),
                    )
                    return
        raise ValueError("Cannot inject swap_tensor: no distinct swappable tensors or elements found")

    raise ValueError(f"Unsupported plant_fault mode: {mode!r}")


def _error_doc(
    msg: str,
    max_ulp: int,
    max_bit_flips: int,
    plant_fault: str,
    inputs_unmodified: bool,
) -> dict[str, Any]:
    return {
        "schema_version": TRISILICON_SCHEMA_VERSION,
        "status": "error",
        "within_threshold": False,
        "exit_code": 2,
        "thresholds": {
            "max_ulp": max(0, int(max_ulp)),
            "max_bit_flips": max(0, int(max_bit_flips)),
        },
        "plant_fault": {
            "mode": plant_fault if plant_fault in PLANT_FAULT_MODES else "none",
            "planted_fault_caught": None,
            "inputs_unmodified": bool(inputs_unmodified),
        },
        "compliance": {
            "vendor_alignment": {
                "cuda": "unverified",
                "rocm": "unverified",
                "metal": "unverified",
            },
            "metal_safe_math": "unverified",
            "warnings": [],
        },
        "pairs": {
            "cuda_vs_rocm": None,
            "cuda_vs_metal": None,
            "rocm_vs_metal": None,
        },
        "consensus_matrix": [],
        "first_divergence": None,
        "envs": {
            "cuda": None,
            "rocm": None,
            "metal": None,
        },
        "error": _sanitize_error(msg),
    }


def run_trisilicon(
    cuda: str,
    rocm: str,
    metal: str,
    cuda_fp: str | None = None,
    rocm_fp: str | None = None,
    metal_fp: str | None = None,
    max_ulp: int = 0,
    max_bit_flips: int = 0,
    plant_fault: str = "none",
) -> dict[str, Any]:
    """Compare CUDA, ROCm, and Apple Metal artifacts pairwise at exact raw-bit granularity."""
    if max_ulp < 0 or max_bit_flips < 0:
        return _error_doc("Thresholds max_ulp and max_bit_flips must be >= 0", max_ulp, max_bit_flips, plant_fault, True)
    if plant_fault not in PLANT_FAULT_MODES:
        return _error_doc(f"Invalid plant_fault mode: {plant_fault!r}", max_ulp, max_bit_flips, plant_fault, True)

    input_paths = (cuda, rocm, metal)
    before_hashes = [_file_sha256(p) for p in input_paths]
    inputs_unmodified = True

    try:
        cuda_b = load_artifact(cuda)
        rocm_b = load_artifact(rocm)
        metal_b = load_artifact(metal)

        envs: dict[str, dict[str, Any] | None] = {
            "cuda": _load_fingerprint_file(cuda_fp) if cuda_fp else cuda_b.env,
            "rocm": _load_fingerprint_file(rocm_fp) if rocm_fp else rocm_b.env,
            "metal": _load_fingerprint_file(metal_fp) if metal_fp else metal_b.env,
        }
        compliance, warnings = _evaluate_compliance(envs)

        cuda_t = dict(cuda_b.tensors)
        rocm_t = dict(rocm_b.tensors)
        metal_t = dict(metal_b.tensors)

        if plant_fault != "none":
            _, _, _, baseline_within = _evaluate_all(cuda_t, rocm_t, metal_t, max_ulp, max_bit_flips)
            if not baseline_within:
                warnings.append("baseline_diverged_before_fault")
            _inject_fault(plant_fault, cuda_t, rocm_t, metal_t)

        pairs, matrix, first_div, all_within = _evaluate_all(cuda_t, rocm_t, metal_t, max_ulp, max_bit_flips)

        after_hashes = [_file_sha256(p) for p in input_paths]
        inputs_unmodified = before_hashes == after_hashes
        if not inputs_unmodified:
            raise RuntimeError("Input artifact changed during trisilicon execution")

        if plant_fault == "none":
            if all_within:
                status = "pass"
                within_threshold = True
                exit_code = 0
                planted_caught: bool | None = None
            else:
                status = "diverged"
                within_threshold = False
                exit_code = 1
                planted_caught = None
        else:
            if all_within:
                status = "hollow_green_trap"
                within_threshold = False
                exit_code = 2
                planted_caught = False
            else:
                status = "fault_caught"
                within_threshold = False
                exit_code = 1
                planted_caught = True

        doc: dict[str, Any] = {
            "schema_version": TRISILICON_SCHEMA_VERSION,
            "status": status,
            "within_threshold": within_threshold,
            "exit_code": exit_code,
            "thresholds": {
                "max_ulp": int(max_ulp),
                "max_bit_flips": int(max_bit_flips),
            },
            "plant_fault": {
                "mode": plant_fault,
                "planted_fault_caught": planted_caught,
                "inputs_unmodified": inputs_unmodified,
            },
            "compliance": compliance,
            "pairs": pairs,
            "consensus_matrix": matrix,
            "first_divergence": first_div,
            "envs": envs,
        }
        validate_trisilicon_schema(doc)
        return doc
    except Exception as exc:
        after_hashes = [_file_sha256(p) for p in input_paths]
        inputs_unmodified = before_hashes == after_hashes
        return _error_doc(str(exc), max_ulp, max_bit_flips, plant_fault, inputs_unmodified)


def render_trisilicon_markdown(doc: Mapping[str, Any]) -> str:
    """Render a PII-free Markdown summary suitable for `Paper 2` (`TriSilicon-BitExact-RL`)."""
    comp = doc.get("compliance", {})
    va = comp.get("vendor_alignment", {})
    lines = [
        f"# TriSilicon 0-ULP Report (`{doc.get('schema_version', '')}`)",
        "",
        f"- **Status:** `{doc.get('status')}` (`exit_code={doc.get('exit_code')}`, `within_threshold={doc.get('within_threshold')}`)",
        f"- **Plant Fault:** `{doc.get('plant_fault', {}).get('mode')}` (`caught={doc.get('plant_fault', {}).get('planted_fault_caught')}`, `inputs_unmodified={doc.get('plant_fault', {}).get('inputs_unmodified')}`)",
        f"- **Thresholds:** `max_ulp={doc.get('thresholds', {}).get('max_ulp')}`, `max_bit_flips={doc.get('thresholds', {}).get('max_bit_flips')}`",
        f"- **Compliance:** `metal_safe_math={comp.get('metal_safe_math')}`, `vendor_alignment={va}`",
    ]
    warnings = comp.get("warnings") or []
    if warnings:
        lines.append(f"- **Warnings:** {', '.join(f'`{w}`' for w in warnings)}")

    if doc.get("error"):
        lines.extend(["", f"- **Error:** `{doc['error']}`"])

    lines.extend(
        [
            "",
            "## Pairwise Summary",
            "",
            "| Pair | Equal | Within | Compared | Differing | Bits | Max ULP | Signed Zero | NaN Payload |",
            "| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    pairs = doc.get("pairs", {})
    for pair_name in ("cuda_vs_rocm", "cuda_vs_metal", "rocm_vs_metal"):
        p = pairs.get(pair_name)
        if p is None:
            lines.append(f"| `{pair_name}` | - | - | - | - | - | - | - | - |")
        else:
            lines.append(
                f"| `{pair_name}` | `{p['all_bitwise_equal']}` | `{p['within_threshold']}` "
                f"| {p['tensors_compared']} | {p['tensors_differing']} | {p['total_differing_bits']} "
                f"| {p['max_ulp']} | {p['signed_zero_mismatches']} | {p['nan_payload_mismatches']} |"
            )

    lines.extend(
        [
            "",
            "## Consensus Matrix",
            "",
            "| Tensor | Dtype | Shape | CUDA sha16 | ROCm sha16 | Metal sha16 | 0-bit Consensus |",
            "| --- | --- | --- | --- | --- | --- | :---: |",
        ]
    )
    for row in doc.get("consensus_matrix", []):
        c_sha = f"`{row['cuda_sha16']}`" if row["cuda_sha16"] else "-"
        r_sha = f"`{row['rocm_sha16']}`" if row["rocm_sha16"] else "-"
        m_sha = f"`{row['metal_sha16']}`" if row["metal_sha16"] else "-"
        lines.append(
            f"| `{row['name']}` | `{row['dtype']}` | `{row['shape']}` "
            f"| {c_sha} | {r_sha} | {m_sha} | `{row['trisilicon_bitexact']}` |"
        )

    fd = doc.get("first_divergence")
    lines.extend(["", "## First Divergence", ""])
    if fd is None:
        lines.append("None.")
    else:
        lines.append(
            f"`pair={fd['pair']}`, `tensor={fd['tensor']}`, `dtype={fd['dtype']}`, "
            f"`element_index={fd['element_index']}`, `bits_a={fd['bits_a_hex']}`, "
            f"`bits_b={fd['bits_b_hex']}`, `xor={fd['xor_hex']}`, "
            f"`differing_bits={fd['differing_bits']}`, `max_ulp={fd['max_ulp']}`"
        )
    return "\n".join(lines)
