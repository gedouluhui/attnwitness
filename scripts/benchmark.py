#!/usr/bin/env python3
"""Reproducible tiled-audit benchmarks with one fresh process per sample."""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
MIB = 1024**2
DEFAULT_MEMORY_CEILING_MIB = 128
SCHEMA_VERSION = 2
BENCHMARK_NAME = "attnwitness-tiled-audit"
COUNT_CATEGORIES = ("forbidden_edge", "missing_edge", "empty_query")
PROFILES = {
    "smoke": {
        "shapes": [{"tokens": 512, "heads": 4}],
        "tile_sizes": [32, 128, 512],
        "repeats": 3,
    },
    "full": {
        "shapes": [
            {"tokens": 256, "heads": 4},
            {"tokens": 512, "heads": 4},
            {"tokens": 1024, "heads": 4},
        ],
        "tile_sizes": [32, 128, 512],
        "repeats": 5,
    },
}


class BenchmarkError(RuntimeError):
    """A benchmark could not produce a valid, policy-compliant report."""


def positive_int(value: Any, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise BenchmarkError(f"{name} must be a positive integer")
    return value


def nearest_rank_percentile(values: list[float], percentile: float) -> float:
    """Return the nearest-rank percentile; p95 of five samples is the maximum."""
    if not values:
        raise ValueError("percentile requires at least one sample")
    if not math.isfinite(percentile) or not 0 <= percentile <= 1:
        raise ValueError("percentile must be finite and in 0..1")
    ordered = sorted(values)
    rank = max(1, math.ceil(percentile * len(ordered)))
    return float(ordered[rank - 1])


def runtime_statistics(values: list[float]) -> tuple[float, float]:
    if not values or any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("runtime samples must be nonempty, finite and nonnegative")
    return float(statistics.median(values)), nearest_rank_percentile(values, 0.95)


def canonical_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                         allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def semantic_result_hash(result: dict) -> str:
    """Hash the complete audit result except tile-shape implementation metadata."""
    semantic = copy.deepcopy(result)
    semantic["coverage"].pop("tile_size", None)
    semantic["coverage"].pop("largest_tile_cells", None)
    return canonical_hash(semantic)


def peak_rss_bytes() -> tuple[int, str]:
    """Read the current process's OS peak RSS, including interpreter and NumPy."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.argtypes = []
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        handle = kernel32.GetCurrentProcess()
        if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(counters.PeakWorkingSetSize), "windows_peak_working_set"
    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux and the BSDs report KiB.
    peak = int(usage) if sys.platform == "darwin" else int(usage) * 1024
    return peak, "rusage_maxrss"


def build_workload(tokens: int, heads: int):
    """Build one deterministic packed relation, broadcast across heads.

    Each head has two forbidden edges, three missing edges and one empty query.
    Only an N x N base mask is allocated; the logical relation is heads * N^2.
    """
    import numpy as np

    from attnwitness import Policy, Token

    segment_size = 64
    policy = Policy([
        Token(f"t{i}", f"s{i // segment_size}", i % segment_size)
        for i in range(tokens)
    ], mode="packed")
    base = np.zeros((tokens, tokens), dtype=bool)
    for start in range(0, tokens, segment_size):
        end = min(tokens, start + segment_size)
        base[start:end, start:end] = np.tril(np.ones((end - start, end - start), dtype=bool))
    base[0, 1] = True       # forbidden future edge
    base[1, 1] = False      # missing self edge
    base[2, :] = False      # missing predecessor edges plus an empty query
    base[-1, 0] = True      # forbidden cross-segment edge
    return np.broadcast_to(base, (heads, tokens, tokens)), policy


def worker_sample(request: dict) -> dict:
    tokens = positive_int(request.get("tokens"), "tokens")
    heads = positive_int(request.get("heads"), "heads")
    tile_size = positive_int(request.get("tile_size"), "tile_size")
    invocation_id = positive_int(request.get("invocation_id"), "invocation_id")
    if tokens < 4:
        raise BenchmarkError("tokens must be at least 4")
    if tile_size > 1024:
        raise BenchmarkError("tile_size must be in 1..1024")

    from attnwitness import audit

    mask, policy = build_workload(tokens, heads)
    gc.collect()
    # ru_maxrss is a high-water mark for the whole process, so the interpreter and the
    # imported libraries are counted too. The ceiling is a budget for the workload, so
    # the increment above this pre-audit baseline is what it is checked against.
    baseline, rss_method = peak_rss_bytes()
    started = time.perf_counter()
    result = audit(mask, policy, batch_size=1, heads=heads, max_cells=heads * tokens**2,
                   tile_size=tile_size, max_findings=128, max_evidence=0)
    elapsed = time.perf_counter() - started
    peak, _ = peak_rss_bytes()
    raw_result = result.to_dict()
    return {
        "process_id": os.getpid(),
        "parent_process_id": os.getppid(),
        "invocation_id": invocation_id,
        "runtime_seconds": elapsed,
        "peak_rss_bytes": peak,
        "workload_peak_bytes": max(peak - baseline, 0),
        "rss_method": rss_method,
        "result": raw_result,
        "result_sha256": semantic_result_hash(raw_result),
        "raw_result_sha256": canonical_hash(raw_result),
    }


def run_sample(shape: dict, tile_size: int, timeout: float, invocation_id: int) -> dict:
    positive_int(invocation_id, "invocation_id")
    request = json.dumps({"tokens": shape["tokens"], "heads": shape["heads"],
                          "tile_size": tile_size, "invocation_id": invocation_id}, sort_keys=True)
    env = dict(os.environ)
    source_path = str(ROOT / "src")
    env["PYTHONPATH"] = source_path + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONIOENCODING"] = "utf-8"
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "--worker", request]
    try:
        completed = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True,
                                   encoding="utf-8", timeout=timeout, check=False)
    except subprocess.TimeoutExpired as error:
        raise BenchmarkError(f"worker timed out after {timeout}s: {shape}, tile={tile_size}") from error
    if completed.returncode:
        raise BenchmarkError(
            f"worker failed ({completed.returncode}) for {shape}, tile={tile_size}:\n{completed.stderr}"
        )
    try:
        sample = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise BenchmarkError(f"worker returned invalid JSON for {shape}, tile={tile_size}") from error
    if not isinstance(sample, dict):
        raise BenchmarkError("worker output must be a JSON object")
    if sample.get("invocation_id") != invocation_id:
        raise BenchmarkError(
            f"worker invocation_id does not match its launch for {shape}, tile={tile_size}"
        )
    if sample.get("parent_process_id") != os.getpid():
        raise BenchmarkError(
            f"worker parent_process_id does not match its launcher for {shape}, tile={tile_size}"
        )
    if sample.get("process_id") == os.getpid():
        raise BenchmarkError(
            f"worker ran in the parent process for {shape}, tile={tile_size}"
        )
    return sample


def summarize_tile(tile_size: int, samples: list[dict]) -> dict:
    median, p95 = runtime_statistics([sample["runtime_seconds"] for sample in samples])
    first = samples[0]
    return {
        "tile_size": tile_size,
        "samples": samples,
        "runtime_median_seconds": median,
        "runtime_p95_seconds": p95,
        "peak_rss_bytes": max(sample["peak_rss_bytes"] for sample in samples),
        "workload_peak_bytes": max(sample.get("workload_peak_bytes",
                                               sample["peak_rss_bytes"])
                                    for sample in samples),
        "status": first["result"]["status"],
        "violation_count": first["result"]["violation_count"],
        "counts": first["result"]["counts"],
        "result_sha256": first["result_sha256"],
        "raw_result_sha256": first["raw_result_sha256"],
    }


def equivalence_key(sample: dict) -> tuple:
    result = sample["result"]
    coverage = result["coverage"]
    exact_coverage = tuple(coverage[name] for name in (
        "total_cells", "checked_cells", "constrained_cells", "sampling",
        "complete_relation_contract", "nonempty_queries", "unconstrained_cells",
    ))
    return (result["status"], result["violation_count"],
            tuple(result["counts"][name] for name in COUNT_CATEGORIES),
            sample["result_sha256"], exact_coverage)


def git_value(*args: str) -> str | None:
    try:
        completed = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True,
                                   text=True, encoding="utf-8", timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return completed.stdout.strip() if completed.returncode == 0 else None


def source_fingerprint() -> str:
    digest = hashlib.sha256()
    paths = sorted((ROOT / "src" / "attnwitness").glob("*.py"))
    paths.append(Path(__file__).resolve())
    for path in paths:
        digest.update(path.relative_to(ROOT).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def collect_environment() -> dict:
    import numpy as np

    import attnwitness

    cpu_model = platform.processor()
    if not cpu_model:
        cpu_model = os.environ.get("PROCESSOR_IDENTIFIER", "unknown")
    return {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "python_executable": sys.executable,
        "numpy": np.__version__,
        "attnwitness": attnwitness.__version__,
        "platform": platform.platform(),
        "os": platform.system(),
        "os_release": platform.release(),
        "machine": platform.machine(),
        "cpu_model": cpu_model,
        "logical_cpu_count": os.cpu_count(),
    }


def collect_source() -> dict:
    return {
        "commit": git_value("rev-parse", "HEAD"),
        "dirty": bool(git_value("status", "--porcelain")),
        "tree_sha256": source_fingerprint(),
        "benchmark_script": "scripts/benchmark.py",
    }


def methodology() -> dict:
    return {
        "process_isolation": "One fresh Python interpreter per sample, bound to a parent-issued invocation_id and verified parent/child PIDs; imports and workload setup are outside timing.",
        "runtime": "Child time.perf_counter around audit only; parent reports median and nearest-rank p95.",
        "memory": "OS peak resident set size for the whole child process, including imports, inputs, audit and result.",
        "workload": "Deterministic packed causal relation with fixed violations; N x N boolean base broadcast across heads.",
        "counts": "Every sample records the complete AuditResult, exact per-category counts and checked/total cells.",
        "hashes": "SHA-256 over canonical JSON; result_sha256 excludes only tile_size and largest_tile_cells.",
        "equivalence": "Status, violation count, exact category counts, semantic result hash and exact coverage must match every tile.",
        "memory_ceiling": "Every child peak RSS must be at or below memory_ceiling_bytes; failure aborts publication.",
    }


def run_benchmark(*, profile: str, shapes: list[dict] | None = None,
                  tile_sizes: list[int] | None = None, repeats: int | None = None,
                  memory_ceiling_bytes: int = DEFAULT_MEMORY_CEILING_MIB * MIB,
                  timeout: float = 120.0) -> dict:
    positive_int(memory_ceiling_bytes, "memory_ceiling_bytes")
    if not math.isfinite(timeout) or timeout <= 0:
        raise BenchmarkError("timeout must be finite and positive")
    preset = PROFILES.get(profile, {})
    shapes = copy.deepcopy(shapes if shapes is not None else preset.get("shapes"))
    tile_sizes = list(tile_sizes if tile_sizes is not None else preset.get("tile_sizes", []))
    repeats = repeats if repeats is not None else preset.get("repeats")
    if not shapes:
        raise BenchmarkError(f"unknown profile {profile!r} and no shapes supplied")
    positive_int(repeats, "repeats")
    if not tile_sizes or len(tile_sizes) != len(set(tile_sizes)):
        raise BenchmarkError("tile_sizes must be a nonempty list of distinct integers")
    for tile_size in tile_sizes:
        positive_int(tile_size, "tile_size")
        if tile_size > 1024:
            raise BenchmarkError("tile_size must be in 1..1024")
    for shape in shapes:
        positive_int(shape.get("tokens"), "tokens")
        positive_int(shape.get("heads"), "heads")
        if shape["tokens"] < 4:
            raise BenchmarkError("tokens must be at least 4")

    cases = []
    invocation_id = 0
    for shape in shapes:
        total_cells = shape["heads"] * shape["tokens"] ** 2
        tile_results = []
        for tile_size in tile_sizes:
            samples = []
            for index in range(repeats):
                invocation_id += 1
                sample = run_sample(shape, tile_size, timeout, invocation_id)
                sample["sample_index"] = index
                samples.append(sample)
            tile_results.append(summarize_tile(tile_size, samples))
        keys = {equivalence_key(sample) for tile in tile_results for sample in tile["samples"]}
        cases.append({
            "tokens": shape["tokens"],
            "heads": shape["heads"],
            "batch_size": 1,
            "total_cells": total_cells,
            "tile_results": tile_results,
            "equivalent": len(keys) == 1,
        })
    report = {
        "schema_version": SCHEMA_VERSION,
        "benchmark": BENCHMARK_NAME,
        "profile": profile,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": collect_environment(),
        "source": collect_source(),
        "methodology": methodology(),
        "memory_ceiling_bytes": memory_ceiling_bytes,
        "cases": cases,
    }
    errors = validate_report(report, profile=profile, memory_ceiling_bytes=memory_ceiling_bytes)
    if errors:
        raise BenchmarkError("benchmark validation failed:\n- " + "\n- ".join(errors))
    report["validation"] = {"passed": True, "errors": []}
    return report


def _is_int(value: Any, minimum: int = 0) -> bool:
    return type(value) is int and value >= minimum


def _is_finite_number(value: Any) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value) and value >= 0
    except OverflowError:
        return False


def _is_hash(value: Any) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(character in "0123456789abcdef" for character in value))


def expected_workload_findings(tokens: int, heads: int) -> list[dict]:
    """Return the deterministic retained findings for build_workload's relation."""
    findings = []
    for category in COUNT_CATEGORIES:
        for head in range(heads):
            if category == "forbidden_edge":
                coordinates = ((0, 1), (tokens - 1, 0))
            elif category == "missing_edge":
                coordinates = ((1, 1), (2, 0), (2, 1), (2, 2))
            else:
                coordinates = ((2, None),)
            for query_index, key_index in coordinates:
                findings.append({
                    "category": category,
                    "batch": 0,
                    "head": head,
                    "query_id": f"t{query_index}",
                    "key_id": None if key_index is None else f"t{key_index}",
                    "query_index": query_index,
                    "key_index": key_index,
                })
    return findings


def expected_workload_preview(tokens: int, heads: int) -> dict:
    """Literal first-batch/head preview for build_workload, including its defects."""
    size = min(tokens, 16)
    visible = []
    for query in range(size):
        row = [key // 64 == query // 64 and key % 64 <= query % 64 for key in range(size)]
        if query == 0:
            row[1] = True
        elif query == 1:
            row[1] = False
        elif query == 2:
            row = [False] * size
        elif query == tokens - 1:
            row[0] = True
        visible.append(row)
    expected = [[1 if key <= query else -1 for key in range(size)] for query in range(size)]
    return {"batch": 0, "head": 0, "ids": [f"t{index}" for index in range(size)],
            "visible": visible, "expected": expected,
            "truncated": tokens > size or heads > 1}


def expected_workload_result(tokens: int, heads: int, tile_size: int) -> dict:
    """Complete canonical AuditResult payload required from this exact workload."""
    total_cells = heads * tokens**2
    return {
        "schema_version": 1,
        "scope": "Hard visibility under the declared contract, not model or training correctness.",
        "status": "VIOLATION",
        "findings": expected_workload_findings(tokens, heads),
        "violation_count": 7 * heads,
        "findings_truncated": False,
        "coverage": {
            "backend": "sdpa", "batch_size": 1, "heads": heads, "length": tokens,
            "total_cells": total_cells, "checked_cells": total_cells,
            "constrained_cells": total_cells, "complete_relation_contract": True,
            "nonempty_queries": heads * tokens, "unconstrained_cells": 0,
            "tile_size": tile_size, "largest_tile_cells": min(tile_size, tokens) ** 2,
            "sampling": False, "max_evidence": 0,
        },
        "preview": expected_workload_preview(tokens, heads),
        "counts": {"forbidden_edge": 2 * heads, "missing_edge": 4 * heads,
                   "empty_query": heads},
        "evidence": [],
        "evidence_truncated": True,
    }


def _canonical_difference(first: Any, second: Any, path: str = "") -> str:
    """Return a stable JSON path to the first schema, type or value difference."""
    if type(first) is not type(second):
        return path or "<value>"
    if isinstance(first, dict):
        for key in sorted(set(first) - set(second), key=str):
            return f"{path}.{key}"
        for key in sorted(set(second) - set(first), key=str):
            return f"{path}.{key}"
        for key in sorted(set(first) & set(second), key=str):
            difference = _canonical_difference(first[key], second[key], f"{path}.{key}")
            if difference:
                return difference
    elif isinstance(first, list):
        for index in range(min(len(first), len(second))):
            difference = _canonical_difference(first[index], second[index], f"{path}[{index}]")
            if difference:
                return difference
        if len(first) != len(second):
            return f"{path}[{min(len(first), len(second))}]"
    elif first != second:
        return path or "<value>"
    return ""


def validate_report(report: Any, *, profile: str, memory_ceiling_bytes: int) -> list[str]:
    """Return every structural, correctness, equivalence and resource-policy error."""
    errors: list[str] = []
    if not isinstance(report, dict):
        return ["report must be a JSON object"]
    if report.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"schema_version must be {SCHEMA_VERSION}")
    if report.get("benchmark") != BENCHMARK_NAME:
        errors.append(f"benchmark must be {BENCHMARK_NAME!r}")
    if report.get("profile") != profile:
        errors.append(f"profile must be {profile!r}")
    if report.get("memory_ceiling_bytes") != memory_ceiling_bytes:
        errors.append("memory ceiling does not match the requested policy")
    environment = report.get("environment")
    if not isinstance(environment, dict):
        errors.append("environment must be an object")
    else:
        for name in ("python", "numpy", "attnwitness", "platform", "machine", "cpu_model"):
            if not isinstance(environment.get(name), str) or not environment[name]:
                errors.append(f"environment.{name} must be nonempty")
        if not _is_int(environment.get("logical_cpu_count"), 1):
            errors.append("environment.logical_cpu_count must be positive")
    source = report.get("source")
    if not isinstance(source, dict):
        errors.append("source must be an object")
    else:
        if not isinstance(source.get("commit"), str) or not source["commit"]:
            errors.append("source.commit must be nonempty")
        if not _is_hash(source.get("tree_sha256")):
            errors.append("source.tree_sha256 must be a SHA-256 digest")

    preset = PROFILES.get(profile)
    expected_shapes = preset["shapes"] if preset else None
    expected_tiles = preset["tile_sizes"] if preset else None
    expected_repeats = preset["repeats"] if preset else None
    cases = report.get("cases")
    if not isinstance(cases, list) or not cases:
        return errors + ["cases must be a nonempty list"]
    if expected_shapes is not None:
        actual_shapes = [{"tokens": case.get("tokens"), "heads": case.get("heads")}
                         for case in cases if isinstance(case, dict)]
        if actual_shapes != expected_shapes:
            errors.append(f"profile {profile!r} requires shapes {expected_shapes!r}")
    process_ids: list[int] = []
    parent_process_ids: list[int] = []
    invocation_ids: list[int] = []
    for case_index, case in enumerate(cases):
        label = f"case[{case_index}]"
        if not isinstance(case, dict):
            errors.append(f"{label} must be an object")
            continue
        tokens, heads = case.get("tokens"), case.get("heads")
        if not _is_int(tokens, 4) or not _is_int(heads, 1):
            errors.append(f"{label} has invalid tokens/heads")
            continue
        if case.get("batch_size") != 1:
            errors.append(f"{label}.batch_size must be 1")
        total_cells = heads * tokens**2
        expected_counts = {"forbidden_edge": 2 * heads, "missing_edge": 4 * heads,
                           "empty_query": heads}
        expected_findings = expected_workload_findings(tokens, heads)
        if case.get("total_cells") != total_cells:
            errors.append(f"{label}.total_cells must equal heads * tokens^2")
        tile_results = case.get("tile_results")
        if not isinstance(tile_results, list) or not tile_results:
            errors.append(f"{label}.tile_results must be a nonempty list")
            continue
        actual_tiles = [tile.get("tile_size") for tile in tile_results
                        if isinstance(tile, dict) and _is_int(tile.get("tile_size"), 1)]
        if expected_tiles is not None and actual_tiles != expected_tiles:
            errors.append(f"{label} requires tile sizes {expected_tiles!r}")
        if len(actual_tiles) != len(set(actual_tiles)):
            errors.append(f"{label} has duplicate tile sizes")
        equivalence_keys = set()
        for tile_index, tile in enumerate(tile_results):
            tile_label = f"{label}.tile[{tile_index}]"
            if not isinstance(tile, dict):
                errors.append(f"{tile_label} must be an object")
                continue
            tile_size = tile.get("tile_size")
            if not _is_int(tile_size, 1) or tile_size > 1024:
                errors.append(f"{tile_label}.tile_size must be in 1..1024")
                continue
            samples = tile.get("samples")
            if not isinstance(samples, list) or not samples:
                errors.append(f"{tile_label}.samples must be a nonempty list")
                continue
            if expected_repeats is not None and len(samples) != expected_repeats:
                errors.append(f"{tile_label} requires {expected_repeats} samples")
            runtimes = []
            peaks = []
            tile_equivalence_keys = set()
            for sample_index, sample in enumerate(samples):
                sample_label = f"{tile_label}.samples[{sample_index}]"
                if not isinstance(sample, dict):
                    errors.append(f"{sample_label} must be an object")
                    continue
                if sample.get("sample_index") != sample_index:
                    errors.append(f"{sample_label}.sample_index is incorrect")
                pid = sample.get("process_id")
                if not _is_int(pid, 1):
                    errors.append(f"{sample_label}.process_id must be positive")
                else:
                    process_ids.append(pid)
                parent_pid = sample.get("parent_process_id")
                if not _is_int(parent_pid, 1):
                    errors.append(f"{sample_label}.parent_process_id must be positive")
                else:
                    parent_process_ids.append(parent_pid)
                    if parent_pid == pid:
                        errors.append(f"{sample_label} must run in a separate process from its parent")
                sample_invocation_id = sample.get("invocation_id")
                if not _is_int(sample_invocation_id, 1):
                    errors.append(f"{sample_label}.invocation_id must be positive")
                else:
                    invocation_ids.append(sample_invocation_id)
                runtime = sample.get("runtime_seconds")
                if not _is_finite_number(runtime):
                    errors.append(f"{sample_label}.runtime_seconds must be finite and nonnegative")
                else:
                    runtimes.append(float(runtime))
                peak = sample.get("peak_rss_bytes")
                if not _is_int(peak, 1):
                    errors.append(f"{sample_label}.peak_rss_bytes must be positive")
                else:
                    peaks.append(peak)
                    # Older recordings carry only the whole-process peak; treat that as
                    # the workload figure rather than silently skipping the check.
                    measured = sample.get("workload_peak_bytes", peak)
                    if not _is_int(measured, 0):
                        errors.append(
                            f"{sample_label}.workload_peak_bytes must be a nonnegative integer")
                    elif measured > memory_ceiling_bytes:
                        errors.append(
                            f"{sample_label} exceeds memory ceiling: "
                            f"{measured} > {memory_ceiling_bytes}")
                result = sample.get("result")
                if not isinstance(result, dict):
                    errors.append(f"{sample_label}.result must be an object")
                    continue
                expected_result = expected_workload_result(tokens, heads, tile_size)
                missing = sorted(set(expected_result) - set(result))
                extra = sorted(set(result) - set(expected_result), key=str)
                if missing:
                    errors.append(f"{sample_label}.result has missing fields: {missing!r}")
                if extra:
                    errors.append(f"{sample_label}.result has unexpected fields: {extra!r}")
                for field, expected in expected_result.items():
                    if field not in result:
                        continue
                    difference = _canonical_difference(result[field], expected)
                    if difference:
                        errors.append(f"{sample_label}.result.{field}{difference} does not match the canonical workload value")
                status = result.get("status")
                if status not in ("PASS", "VIOLATION"):
                    errors.append(f"{sample_label}.result.status is invalid")
                if status != "VIOLATION":
                    errors.append(f"{sample_label}.result.status must be VIOLATION for the exact workload")
                if result.get("findings") != expected_findings:
                    errors.append(f"{sample_label}.result.findings must retain every exact workload witness")
                if result.get("findings_truncated") is not False:
                    errors.append(f"{sample_label}.result.findings_truncated must be false")
                counts = result.get("counts")
                if not isinstance(counts, dict) or set(counts) != set(COUNT_CATEGORIES):
                    errors.append(f"{sample_label}.result.counts has invalid categories")
                    continue
                if any(not _is_int(counts[name]) for name in COUNT_CATEGORIES):
                    errors.append(f"{sample_label}.result.counts must be nonnegative integers")
                    continue
                if counts != expected_counts:
                    errors.append(f"{sample_label}.result.counts must equal exact workload counts {expected_counts!r}")
                violation_count = result.get("violation_count")
                if violation_count != sum(counts.values()):
                    errors.append(f"{sample_label}.result.violation_count is not exact")
                if violation_count != sum(expected_counts.values()):
                    errors.append(f"{sample_label}.result.violation_count must equal exact workload total")
                if status == "PASS" and violation_count != 0:
                    errors.append(f"{sample_label} PASS has violations")
                if status == "VIOLATION" and (not _is_int(violation_count, 1)):
                    errors.append(f"{sample_label} VIOLATION has no violations")
                coverage = result.get("coverage")
                if not isinstance(coverage, dict):
                    errors.append(f"{sample_label}.result.coverage must be an object")
                    continue
                expected_coverage = {
                    "backend": "sdpa",
                    "batch_size": 1,
                    "heads": heads,
                    "length": tokens,
                    "total_cells": total_cells,
                    "checked_cells": total_cells,
                    "constrained_cells": total_cells,
                    "complete_relation_contract": True,
                    "nonempty_queries": heads * tokens,
                    "unconstrained_cells": 0,
                    "tile_size": tile_size,
                    "largest_tile_cells": min(tile_size, tokens) ** 2,
                    "sampling": False,
                    "max_evidence": 0,
                }
                for name, expected in expected_coverage.items():
                    actual = coverage.get(name)
                    if type(expected) is bool:
                        valid = actual is expected
                    elif type(expected) is int:
                        valid = _is_int(actual) and actual == expected
                    else:
                        valid = actual == expected
                    if not valid:
                        errors.append(f"{sample_label}.result.coverage.{name} must equal {expected!r}")
                try:
                    if sample.get("result_sha256") != semantic_result_hash(result):
                        errors.append(f"{sample_label}.result_sha256 does not match the result")
                except (AttributeError, TypeError, ValueError, RecursionError) as error:
                    errors.append(f"{sample_label}.result_sha256 cannot hash malformed result: {error}")
                try:
                    if sample.get("raw_result_sha256") != canonical_hash(result):
                        errors.append(f"{sample_label}.raw_result_sha256 does not match the result")
                except (TypeError, ValueError, RecursionError) as error:
                    errors.append(f"{sample_label}.raw_result_sha256 cannot hash malformed result: {error}")
                try:
                    key = equivalence_key(sample)
                    equivalence_keys.add(key)
                    tile_equivalence_keys.add(key)
                except (KeyError, TypeError) as error:
                    errors.append(f"{sample_label} cannot form an equivalence key: {error}")
            if len(tile_equivalence_keys) != 1:
                errors.append(f"{label} tile equivalence failed at tile_size={tile_size}")
            if runtimes:
                median, p95 = runtime_statistics(runtimes)
                for field, expected in (("runtime_median_seconds", median),
                                        ("runtime_p95_seconds", p95)):
                    actual = tile.get(field)
                    if not _is_finite_number(actual):
                        errors.append(f"{tile_label}.{field} must be finite and nonnegative")
                    elif not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
                        errors.append(f"{tile_label}.{field} is incorrect")
            if peaks and (not _is_int(tile.get("peak_rss_bytes"), 1)
                          or tile.get("peak_rss_bytes") != max(peaks)):
                errors.append(f"{tile_label}.peak_rss_bytes must equal the maximum sample")
            if samples and isinstance(samples[0], dict) and isinstance(samples[0].get("result"), dict):
                first = samples[0]
                for aggregate, expected in (
                    ("status", first["result"].get("status")),
                    ("violation_count", first["result"].get("violation_count")),
                    ("counts", first["result"].get("counts")),
                    ("result_sha256", first.get("result_sha256")),
                    ("raw_result_sha256", first.get("raw_result_sha256")),
                ):
                    if tile.get(aggregate) != expected:
                        errors.append(f"{tile_label}.{aggregate} does not match its samples")
        if len(equivalence_keys) != 1 or case.get("equivalent") is not True:
            errors.append(f"{label} tile equivalence failed across tile sizes")
    if invocation_ids != list(range(1, len(invocation_ids) + 1)):
        errors.append("invocation_id values must be contiguous, unique and ordered by actual child launch")
    if len(set(parent_process_ids)) > 1:
        errors.append("all samples must have the same parent_process_id")
    if process_ids and parent_process_ids and parent_process_ids[0] in process_ids:
        errors.append("every sample must run in a separate process from its parent")
    return errors


def write_report(report: dict, output: Path) -> None:
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(output)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=tuple(PROFILES), default="smoke")
    parser.add_argument("--output", type=Path, default=ROOT / "benchmarks" / "v03" / "smoke.json")
    parser.add_argument("--memory-ceiling-mib", type=int, default=DEFAULT_MEMORY_CEILING_MIB)
    parser.add_argument("--timeout", type=float, default=120.0,
                        help="per-child timeout in seconds (default: 120)")
    parser.add_argument("--worker", metavar="REQUEST_JSON", help=argparse.SUPPRESS)
    parser.add_argument("--validate", type=Path, metavar="REPORT_JSON",
                        help="validate an existing raw report instead of running samples")
    args = parser.parse_args(argv)
    try:
        if args.memory_ceiling_mib <= 0:
            raise BenchmarkError("memory ceiling must be positive")
        ceiling = args.memory_ceiling_mib * MIB
        if args.worker is not None:
            request = json.loads(args.worker)
            print(json.dumps(worker_sample(request), sort_keys=True, allow_nan=False))
            return 0
        if args.validate is not None:
            report = json.loads(args.validate.read_text(encoding="utf-8"))
            errors = validate_report(report, profile=args.profile, memory_ceiling_bytes=ceiling)
            if errors:
                raise BenchmarkError("report validation failed:\n- " + "\n- ".join(errors))
            print(f"benchmark: VALID ({args.validate})")
            return 0
        report = run_benchmark(profile=args.profile, memory_ceiling_bytes=ceiling, timeout=args.timeout)
        write_report(report, args.output)
        print(f"benchmark: PASS ({len(report['cases'])} shapes, {args.output})")
        return 0
    except (BenchmarkError, ValueError, OSError, json.JSONDecodeError, RecursionError) as error:
        print(f"benchmark: FAILED: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
