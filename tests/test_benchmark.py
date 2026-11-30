"""Behavioral contracts for the reproducible separate-process benchmark."""
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "benchmark.py"
SPEC = importlib.util.spec_from_file_location("attnwitness_benchmark", SCRIPT)
benchmark = importlib.util.module_from_spec(SPEC) if SPEC else None
if benchmark is not None:
    SPEC.loader.exec_module(benchmark)


def canonical_hash(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def semantic_hash(result):
    semantic = copy.deepcopy(result)
    coverage = semantic.get("coverage")
    if isinstance(coverage, dict):
        coverage.pop("tile_size", None)
        coverage.pop("largest_tile_cells", None)
    return canonical_hash(semantic)


def expected_findings():
    findings = []
    for category in ("forbidden_edge", "missing_edge", "empty_query"):
        for head in range(4):
            if category == "forbidden_edge":
                coordinates = ((0, 1), (511, 0))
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


def expected_preview(tokens=512, heads=4):
    size = min(tokens, 16)
    ids = [f"t{index}" for index in range(size)]
    visible = []
    for query in range(size):
        row = [query < 64 and key < 64 and key <= query for key in range(size)]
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
    return {"batch": 0, "head": 0, "ids": ids, "visible": visible, "expected": expected,
            "truncated": tokens > size or heads > 1}


def result_fixture(tile_size, *, status="VIOLATION", counts=None, process_id=100,
                   parent_process_id=1_000, invocation_id=1):
    counts = counts or {"forbidden_edge": 8, "missing_edge": 16, "empty_query": 4}
    result = {
        "schema_version": 1,
        "scope": "Hard visibility under the declared contract, not model or training correctness.",
        "status": status,
        "findings": expected_findings(),
        "violation_count": sum(counts.values()),
        "findings_truncated": False,
        "coverage": {
            "backend": "sdpa",
            "batch_size": 1,
            "heads": 4,
            "length": 512,
            "total_cells": 1_048_576,
            "checked_cells": 1_048_576,
            "constrained_cells": 1_048_576,
            "complete_relation_contract": True,
            "nonempty_queries": 2_048,
            "unconstrained_cells": 0,
            "tile_size": tile_size,
            "largest_tile_cells": min(tile_size, 512) ** 2,
            "sampling": False,
            "max_evidence": 0,
        },
        "preview": expected_preview(),
        "counts": counts,
        "evidence": [],
        "evidence_truncated": True,
    }
    return {
        "sample_index": 0,
        "process_id": process_id,
        "parent_process_id": parent_process_id,
        "invocation_id": invocation_id,
        "runtime_seconds": 1.0,
        "peak_rss_bytes": 64 * 1024**2,
        "rss_method": "test_peak_rss",
        "result": result,
        "result_sha256": semantic_hash(result),
        "raw_result_sha256": canonical_hash(result),
    }


def rehash_sample(sample):
    sample["result_sha256"] = semantic_hash(sample["result"])
    sample["raw_result_sha256"] = canonical_hash(sample["result"])


def tile_fixture(tile_size, first_pid, first_invocation):
    samples = []
    for index, seconds in enumerate((1.0, 2.0, 3.0)):
        sample = result_fixture(tile_size, process_id=first_pid + index,
                                invocation_id=first_invocation + index)
        sample["sample_index"] = index
        sample["runtime_seconds"] = seconds
        samples.append(sample)
    first = samples[0]
    return {
        "tile_size": tile_size,
        "samples": samples,
        "runtime_median_seconds": 2.0,
        "runtime_p95_seconds": 3.0,
        "peak_rss_bytes": 64 * 1024**2,
        "status": first["result"]["status"],
        "violation_count": first["result"]["violation_count"],
        "counts": first["result"]["counts"],
        "result_sha256": first["result_sha256"],
        "raw_result_sha256": first["raw_result_sha256"],
    }


def report_fixture():
    tiles = [tile_fixture(size, 100 + index * 10, 1 + index * 3)
             for index, size in enumerate((32, 128, 512))]
    return {
        "schema_version": 2,
        "benchmark": "attnwitness-tiled-audit",
        "profile": "smoke",
        "environment": {
            "python": "3.12", "numpy": "2.0", "attnwitness": "0.2.3",
            "platform": "test-platform", "machine": "x86_64", "cpu_model": "test-cpu",
            "logical_cpu_count": 8,
        },
        "source": {"commit": "a" * 40, "tree_sha256": "b" * 64},
        "memory_ceiling_bytes": 128 * 1024**2,
        "cases": [{
            "tokens": 512,
            "heads": 4,
            "batch_size": 1,
            "total_cells": 1_048_576,
            "tile_results": tiles,
            "equivalent": True,
        }],
    }


class BenchmarkValidationTests(unittest.TestCase):
    def setUp(self):
        if benchmark is None:
            self.fail(f"benchmark entrypoint is missing: {SCRIPT}")

    def test_nearest_rank_runtime_statistics_use_literal_expectations(self):
        self.assertEqual(benchmark.runtime_statistics([1, 2, 3, 4, 5]), (3.0, 5.0))
        self.assertEqual(benchmark.runtime_statistics(list(range(1, 21))), (10.5, 19.0))

    def test_result_hash_ignores_only_tile_geometry(self):
        first = result_fixture(32)["result"]
        second = result_fixture(512)["result"]
        self.assertEqual(semantic_hash(first), semantic_hash(second))
        changed = copy.deepcopy(second)
        changed["counts"]["missing_edge"] += 1
        changed["violation_count"] += 1
        self.assertNotEqual(semantic_hash(first), semantic_hash(changed))

    def test_complete_million_cell_report_passes_validation(self):
        self.assertEqual(benchmark.validate_report(report_fixture(), profile="smoke",
                                                   memory_ceiling_bytes=128 * 1024**2), [])

    def test_profile_and_hardware_provenance_are_required(self):
        report = report_fixture()
        report["profile"] = "full"
        del report["environment"]["cpu_model"]
        errors = benchmark.validate_report(report, profile="smoke", memory_ceiling_bytes=128 * 1024**2)
        self.assertTrue(any("profile" in error for error in errors), errors)
        self.assertTrue(any("cpu_model" in error for error in errors), errors)

    def test_tile_count_mismatch_is_rejected(self):
        report = report_fixture()
        tile = report["cases"][0]["tile_results"][1]
        tile["samples"][0]["result"]["counts"]["missing_edge"] += 1
        errors = benchmark.validate_report(report, profile="smoke", memory_ceiling_bytes=128 * 1024**2)
        self.assertTrue(any("equivalence" in error for error in errors), errors)

    def test_tile_verdict_mismatch_is_rejected(self):
        report = report_fixture()
        tile = report["cases"][0]["tile_results"][1]
        tile["samples"][0]["result"]["status"] = "PASS"
        errors = benchmark.validate_report(report, profile="smoke", memory_ceiling_bytes=128 * 1024**2)
        self.assertTrue(any("equivalence" in error for error in errors), errors)

    def test_memory_ceiling_violation_is_rejected(self):
        report = report_fixture()
        report["cases"][0]["tile_results"][0]["samples"][0]["peak_rss_bytes"] = 129 * 1024**2
        errors = benchmark.validate_report(report, profile="smoke", memory_ceiling_bytes=128 * 1024**2)
        self.assertTrue(any("memory ceiling" in error for error in errors), errors)

    def test_inexact_counters_and_forged_hashes_are_rejected(self):
        report = report_fixture()
        sample = report["cases"][0]["tile_results"][0]["samples"][0]
        sample["result"]["coverage"]["checked_cells"] -= 1
        sample["result_sha256"] = "0" * 64
        errors = benchmark.validate_report(report, profile="smoke", memory_ceiling_bytes=128 * 1024**2)
        self.assertTrue(any("checked_cells" in error for error in errors), errors)
        self.assertTrue(any("result_sha256" in error for error in errors), errors)

    def test_missing_exact_coverage_fields_are_rejected_after_rehash(self):
        for field in ("nonempty_queries", "unconstrained_cells", "complete_relation_contract"):
            with self.subTest(field=field):
                report = report_fixture()
                sample = report["cases"][0]["tile_results"][0]["samples"][0]
                del sample["result"]["coverage"][field]
                rehash_sample(sample)
                errors = benchmark.validate_report(report, profile="smoke",
                                                   memory_ceiling_bytes=128 * 1024**2)
                self.assertTrue(any(field in error for error in errors), errors)

    def test_contradictory_exact_coverage_is_rejected_after_rehash(self):
        cases = (
            ("nonempty_queries", 2_047),
            ("unconstrained_cells", 1),
            ("complete_relation_contract", False),
            ("constrained_cells", 1_048_575),
            ("largest_tile_cells", 1),
        )
        for field, value in cases:
            with self.subTest(field=field):
                report = report_fixture()
                sample = report["cases"][0]["tile_results"][0]["samples"][0]
                sample["result"]["coverage"][field] = value
                rehash_sample(sample)
                errors = benchmark.validate_report(report, profile="smoke",
                                                   memory_ceiling_bytes=128 * 1024**2)
                self.assertTrue(any(field in error for error in errors), errors)

    def test_exact_nonzero_workload_counters_are_required_after_rehash(self):
        for field in ("forbidden_edge", "missing_edge", "empty_query"):
            with self.subTest(field=field):
                report = report_fixture()
                sample = report["cases"][0]["tile_results"][0]["samples"][0]
                sample["result"]["counts"][field] = 0
                sample["result"]["violation_count"] = sum(sample["result"]["counts"].values())
                rehash_sample(sample)
                errors = benchmark.validate_report(report, profile="smoke",
                                                   memory_ceiling_bytes=128 * 1024**2)
                self.assertTrue(any("counts" in error for error in errors), errors)

    def test_retained_finding_witnesses_are_required_after_rehash(self):
        for mutation in ("missing", "empty", "truncated"):
            with self.subTest(mutation=mutation):
                report = report_fixture()
                result = report["cases"][0]["tile_results"][0]["samples"][0]["result"]
                if mutation == "missing":
                    del result["findings"]
                elif mutation == "empty":
                    result["findings"] = []
                else:
                    result["findings_truncated"] = True
                rehash_sample(report["cases"][0]["tile_results"][0]["samples"][0])
                errors = benchmark.validate_report(report, profile="smoke",
                                                   memory_ceiling_bytes=128 * 1024**2)
                self.assertTrue(any("findings" in error for error in errors), errors)

    def test_complete_audit_result_fields_are_required_after_rehash(self):
        fields = ("schema_version", "scope", "status", "findings", "violation_count",
                  "findings_truncated", "coverage", "preview", "counts", "evidence",
                  "evidence_truncated")
        for field in fields:
            with self.subTest(field=field):
                report = report_fixture()
                sample = report["cases"][0]["tile_results"][0]["samples"][0]
                del sample["result"][field]
                rehash_sample(sample)
                errors = benchmark.validate_report(report, profile="smoke",
                                                   memory_ceiling_bytes=128 * 1024**2)
                self.assertTrue(any(field in error for error in errors), errors)

    def test_extra_audit_result_fields_are_rejected_after_rehash(self):
        for container, field in (("result", "fabricated"), ("result.coverage", "fabricated"),
                                 ("result.counts", "fabricated"), ("result.preview", "fabricated")):
            with self.subTest(container=container):
                report = report_fixture()
                result = report["cases"][0]["tile_results"][0]["samples"][0]["result"]
                target = result if container == "result" else result[container.split(".")[1]]
                target[field] = "untrusted"
                rehash_sample(report["cases"][0]["tile_results"][0]["samples"][0])
                errors = benchmark.validate_report(report, profile="smoke",
                                                   memory_ceiling_bytes=128 * 1024**2)
                self.assertTrue(any(field in error for error in errors), errors)

    def test_canonical_preview_and_evidence_semantics_are_enforced_after_rehash(self):
        mutations = (
            ("preview", {}),
            ("preview", expected_preview() | {"visible": []}),
            ("preview", expected_preview() | {"expected": [[True] * 16 for _ in range(16)]}),
            ("preview", expected_preview() | {"ids": list(range(16))}),
            ("preview", expected_preview() | {"truncated": False}),
            ("evidence", [{"finding_index": 0, "fabricated": True}]),
            ("evidence_truncated", False),
        )
        for field, value in mutations:
            with self.subTest(field=field, value=value):
                report = report_fixture()
                sample = report["cases"][0]["tile_results"][0]["samples"][0]
                sample["result"][field] = value
                rehash_sample(sample)
                errors = benchmark.validate_report(report, profile="smoke",
                                                   memory_ceiling_bytes=128 * 1024**2)
                self.assertTrue(any(field in error for error in errors), errors)

    def test_audit_result_wrong_json_types_are_rejected_after_rehash(self):
        fields = ("schema_version", "scope", "status", "findings", "violation_count",
                  "findings_truncated", "coverage", "preview", "counts", "evidence_truncated")
        malformed = (None, [], {}, "forged", True, 1.5)
        for field in fields:
            for value in malformed:
                with self.subTest(field=field, value=value):
                    if field == "evidence_truncated" and value is True:
                        continue  # True is the canonical value for max_evidence=0.
                    report = report_fixture()
                    sample = report["cases"][0]["tile_results"][0]["samples"][0]
                    sample["result"][field] = value
                    rehash_sample(sample)
                    errors = benchmark.validate_report(report, profile="smoke",
                                                       memory_ceiling_bytes=128 * 1024**2)
                    self.assertTrue(any(field in error for error in errors), errors)

    def test_malformed_tile_sizes_and_runtime_summaries_fail_closed(self):
        for field, value in (("tile_size", []), ("runtime_median_seconds", "2.0"),
                             ("runtime_p95_seconds", {}), ("peak_rss_bytes", []),
                             ("runtime_median_seconds", 10**1000)):
            with self.subTest(field=field, value=value):
                report = report_fixture()
                report["cases"][0]["tile_results"][0][field] = value
                errors = benchmark.validate_report(report, profile="smoke",
                                                   memory_ceiling_bytes=128 * 1024**2)
                self.assertTrue(any(field in error for error in errors), errors)

    def test_arbitrary_json_field_types_never_escape_validator(self):
        malformed = (None, [], {}, "unexpected", True, 1.5)
        paths = (
            ("cases",), ("cases", 0), ("cases", 0, "tile_results"),
            ("cases", 0, "tile_results", 0), ("cases", 0, "tile_results", 0, "tile_size"),
            ("cases", 0, "tile_results", 0, "samples"),
            ("cases", 0, "tile_results", 0, "samples", 0),
            ("cases", 0, "tile_results", 0, "samples", 0, "runtime_seconds"),
            ("cases", 0, "tile_results", 0, "samples", 0, "result"),
            ("cases", 0, "tile_results", 0, "samples", 0, "result", "coverage"),
            ("cases", 0, "tile_results", 0, "samples", 0, "result", "preview"),
            ("cases", 0, "tile_results", 0, "samples", 0, "result", "findings"),
            ("cases", 0, "tile_results", 0, "samples", 0, "result", "counts"),
        )
        for path in paths:
            for value in malformed:
                with self.subTest(path=path, value=value):
                    report = report_fixture()
                    target = report
                    for key in path[:-1]:
                        target = target[key]
                    target[path[-1]] = value
                    errors = benchmark.validate_report(report, profile="smoke",
                                                       memory_ceiling_bytes=128 * 1024**2)
                    self.assertIsInstance(errors, list)

    def test_excessively_nested_json_fails_without_traceback(self):
        nested = []
        for _ in range(2_000):
            nested = [nested]
        report = report_fixture()
        report["cases"][0]["tile_results"][0]["samples"][0]["result"]["scope"] = nested
        errors = benchmark.validate_report(report, profile="smoke",
                                           memory_ceiling_bytes=128 * 1024**2)
        self.assertTrue(any("scope" in error for error in errors), errors)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested.json"
            path.write_text('{"cases":' + "[" * 2_000 + "]" * 2_000 + "}", encoding="utf-8")
            completed = subprocess.run(
                [sys.executable, "-B", str(SCRIPT), "--validate", str(path), "--profile", "smoke"],
                cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=60,
            )
        self.assertEqual(completed.returncode, 2, completed.stderr)
        self.assertIn("FAILED", completed.stderr)
        self.assertNotIn("Traceback", completed.stderr)

    def test_malformed_json_report_cli_reports_controlled_failure(self):
        report = report_fixture()
        report["cases"][0]["tile_results"][0]["runtime_median_seconds"] = "2.0"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "malformed.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            completed = subprocess.run(
                [sys.executable, "-B", str(SCRIPT), "--validate", str(path), "--profile", "smoke"],
                cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=60,
            )
        self.assertEqual(completed.returncode, 2, completed.stderr)
        self.assertIn("runtime_median_seconds", completed.stderr)
        self.assertIn("FAILED", completed.stderr)
        self.assertNotIn("Traceback", completed.stderr)

    def test_equivalence_cannot_pass_vacuously_without_coverage(self):
        report = report_fixture()
        for tile in report["cases"][0]["tile_results"]:
            for sample in tile["samples"]:
                del sample["result"]["coverage"]
                rehash_sample(sample)
        errors = benchmark.validate_report(report, profile="smoke", memory_ceiling_bytes=128 * 1024**2)
        self.assertTrue(any("equivalence" in error for error in errors), errors)

    def test_benign_process_id_reuse_with_distinct_launches_is_accepted(self):
        report = report_fixture()
        samples = [sample for tile in report["cases"][0]["tile_results"] for sample in tile["samples"]]
        for sample in samples:
            sample["process_id"] = 100
        self.assertEqual(benchmark.validate_report(report, profile="smoke",
                                                   memory_ceiling_bytes=128 * 1024**2), [])

    def test_forged_same_process_identity_is_rejected(self):
        report = report_fixture()
        sample = report["cases"][0]["tile_results"][0]["samples"][0]
        sample["process_id"] = sample["parent_process_id"]
        errors = benchmark.validate_report(report, profile="smoke", memory_ceiling_bytes=128 * 1024**2)
        self.assertTrue(any("separate process" in error for error in errors), errors)

    def test_missing_or_replayed_launch_identity_is_rejected(self):
        for mutation in ("missing", "duplicate", "out_of_order"):
            with self.subTest(mutation=mutation):
                report = report_fixture()
                samples = report["cases"][0]["tile_results"][0]["samples"]
                if mutation == "missing":
                    del samples[0]["invocation_id"]
                elif mutation == "duplicate":
                    samples[1]["invocation_id"] = samples[0]["invocation_id"]
                else:
                    samples[0]["invocation_id"] = 99
                errors = benchmark.validate_report(report, profile="smoke",
                                                   memory_ceiling_bytes=128 * 1024**2)
                self.assertTrue(any("invocation_id" in error for error in errors), errors)

    def test_parent_rejects_stale_child_launch_identity(self):
        real_run = subprocess.run
        outputs = []
        for pid, invocation_id in ((101, 1), (102, 1)):
            sample = result_fixture(32, process_id=pid, parent_process_id=os.getpid(),
                                    invocation_id=invocation_id)
            outputs.append(subprocess.CompletedProcess([], 0, json.dumps(sample), ""))

        def fake_run(command, **kwargs):
            if command and command[0] == "git":
                return real_run(command, **kwargs)
            return outputs.pop(0)

        with mock.patch.object(benchmark.subprocess, "run", side_effect=fake_run):
            with self.assertRaisesRegex(benchmark.BenchmarkError, "invocation_id"):
                benchmark.run_benchmark(
                    profile="custom", shapes=[{"tokens": 512, "heads": 4}],
                    tile_sizes=[32], repeats=2, memory_ceiling_bytes=128 * 1024**2,
                )

    def test_nonfinite_runtime_and_invalid_percentile_are_rejected(self):
        with self.assertRaises(ValueError):
            benchmark.runtime_statistics([])
        with self.assertRaises(ValueError):
            benchmark.nearest_rank_percentile([1, 2], 1.1)
        report = report_fixture()
        report["cases"][0]["tile_results"][0]["samples"][0]["runtime_seconds"] = math.nan
        errors = benchmark.validate_report(report, profile="smoke", memory_ceiling_bytes=128 * 1024**2)
        self.assertTrue(any("runtime_seconds" in error for error in errors), errors)

    def test_worker_returns_exact_counts_in_a_real_child_process(self):
        request = json.dumps({"tokens": 128, "heads": 2, "tile_size": 32, "invocation_id": 7})
        completed = subprocess.run(
            [sys.executable, "-B", str(SCRIPT), "--worker", request],
            cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=60,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        sample = json.loads(completed.stdout)
        self.assertNotEqual(sample["process_id"], __import__("os").getpid())
        self.assertEqual(sample.get("parent_process_id"), __import__("os").getpid())
        self.assertEqual(sample.get("invocation_id"), 7)
        self.assertEqual(sample["result"]["status"], "VIOLATION")
        self.assertEqual(sample["result"]["counts"],
                         {"forbidden_edge": 4, "missing_edge": 8, "empty_query": 2})
        self.assertEqual(sample["result"]["violation_count"], 14)
        self.assertEqual(sample["result"]["coverage"]["checked_cells"], 2 * 128**2)
        self.assertLessEqual(sample["result"]["coverage"]["largest_tile_cells"], 32**2)
        self.assertGreater(sample["peak_rss_bytes"], 0)

    def test_small_matrix_run_aggregates_fresh_processes_and_equivalent_tiles(self):
        report = benchmark.run_benchmark(
            profile="custom",
            shapes=[{"tokens": 128, "heads": 2}],
            tile_sizes=[32, 64],
            repeats=2,
            memory_ceiling_bytes=128 * 1024**2,
        )
        self.assertEqual(benchmark.validate_report(report, profile="custom",
                                                   memory_ceiling_bytes=128 * 1024**2), [])
        tiles = report["cases"][0]["tile_results"]
        self.assertEqual([tile["runtime_median_seconds"] for tile in tiles],
                         [(tile["samples"][0]["runtime_seconds"] + tile["samples"][1]["runtime_seconds"]) / 2
                          for tile in tiles])
        samples = [sample for tile in tiles for sample in tile["samples"]]
        self.assertEqual([sample.get("invocation_id") for sample in samples], [1, 2, 3, 4])
        self.assertTrue(all(sample["process_id"] != sample.get("parent_process_id") for sample in samples))
        self.assertTrue(report["cases"][0]["equivalent"])


if __name__ == "__main__":
    unittest.main()
