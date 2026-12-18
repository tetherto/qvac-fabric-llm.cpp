#!/usr/bin/env python3
"""The CosyVoice3 Core ML benchmark driver's parsing and pass rules, without a
model: the status file it reads is the one cosyvoice-bench writes
({"status": {...}, "construction": {...}}), a Core ML arm whose stages did not
reach Core ML does not count, and a missing comparison fails the verdict."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "bench-cosyvoice3-coreml.py"
spec = importlib.util.spec_from_file_location("bench_cosyvoice3", SCRIPT)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)

STAGES = ("frontend", "f0", "hift")


def stage(name, state, route):
    # The shape of qvac_coreml::to_json(SlotStatus), as Engine::coreml_status() prints it.
    return {"stage": name, "function": "main", "state": state, "route": route, "compute_units": "cpu_and_ane",
            "label": "coreml-ane" if state == "ready" else "ggml", "artifact_key": None, "path": None,
            "hint": None, "timings_ms": {"queued": 1, "digest": 2, "write": 3, "compile": 4, "load": 5, "warm": 6},
            "bytes_on_disk": 0, "error": None, "error_class": None}


def status_file(states, route, success=True, nothing=False):
    stages = [stage(n, states[i] if isinstance(states, list) else states, route) for i, n in enumerate(STAGES)]
    return json.dumps({
        "status": {"schema": 1, "engine": "cosyvoice3", "cache_dir": "/c",
                   "generation": {"supported": True, "reason": None}, "stages": stages},
        "construction": {"group": "construction", "success": success, "nothing_to_prepare": nothing,
                         "slots": stages, "skipped_route_none": []},
    }) + "\n"


def bench_json(labels, runs=3, work=None):
    timing = {"n": runs, "min_ms": 1.0, "median_ms": 10.0, "mean_ms": 10.0, "p95_ms": 10.0, "max_ms": 10.0}
    return json.dumps({
        "backend": "MTL0", "runs": runs,
        "coreml": {"frontend": labels, "f0": labels, "hift": labels, "pending": False},
        "work": work or {"speech_tokens": 205, "decode_steps": 0, "tm": 960, "mel_len": 410, "n_samples": 196800},
        "stages": {k: dict(timing) for k in ("total", *bench.STAGES)},
    })


class Driver(unittest.TestCase):
    def row(self, status_text, labels="coreml-ane", runs=3, work=None, power="ac"):
        with tempfile.TemporaryDirectory() as d:
            st, out = Path(d) / "s.json", Path(d) / "b.json"
            st.write_text(status_text)
            out.write_text(bench_json(labels, runs, work))
            return bench.collect_row("t", 0, power, "load: 123.0 ms\n", "  1000  maximum resident set size\n"
                                     "  2000  peak memory footprint\n",
                                     out, st)

    def test_parses_the_nested_status(self):
        r = self.row(status_file("ready", "cached"))
        self.assertEqual(r["routes"], {s: "cached" for s in STAGES})
        self.assertEqual(r["states"], {s: "ready" for s in STAGES})
        self.assertEqual(r["timings_ms"]["hift"]["load"], 5)
        self.assertEqual(r["construction"], {"success": True, "nothing_to_prepare": False})
        self.assertEqual(r["construct_ms"], 123.0)
        self.assertEqual((r["max_rss"], r["peak_footprint"]), (1000, 2000))
        self.assertEqual(r["labels"]["hift"], "coreml-ane")
        self.assertEqual(bench.row_errors("warm_generated", r, **bench.ARM_RULES["warm_generated"]), [])

    def test_memory_degrade_does_not_count(self):
        # A memory-degraded stage prints "disabled" (no reason in the state).
        r = self.row(status_file("disabled", "none"), labels="ggml")
        errors = bench.row_errors("cold_generate", r, **bench.ARM_RULES["cold_generate"])
        self.assertTrue(any("is disabled" in e for e in errors), errors)

    def test_failing_states(self):
        for state in ("absent", "no_template", "failed", "retired", "deferred(memory)", "unsupported(os)"):
            r = self.row(status_file(state, "none"), labels="ggml")
            errors = bench.row_errors("cold_generate", r, **bench.ARM_RULES["cold_generate"])
            self.assertTrue(any(f"is {state}" in e for e in errors), (state, errors))

    def test_a_core_ml_arm_needs_stages(self):
        r = self.row(json.dumps({"status": {}, "construction": {}}), labels="ggml")
        errors = bench.row_errors("cold_generate", r, **bench.ARM_RULES["cold_generate"])
        self.assertTrue(any("no front-end" in e for e in errors), errors)

    def test_construct_runs_must_prepare_and_succeed(self):
        for text in (status_file("ready", "generated", success=False), status_file("ready", "generated", nothing=True),
                     status_file(["ready", "ready", "loading"], "generated")):
            r = self.row(text)
            self.assertNotEqual(bench.row_errors("time_to_ready", r, **bench.ARM_RULES["time_to_ready"]), [])
        r = self.row(status_file("ready", "generated"))
        self.assertEqual(bench.row_errors("time_to_ready", r, **bench.ARM_RULES["time_to_ready"]), [])

    def test_warm_and_cached_runs_must_run_on_core_ml(self):
        r = self.row(status_file("ready", "cached"), labels="ggml")
        for arm in ("cached_startup", "warm_generated"):
            errors = bench.row_errors(arm, r, **bench.ARM_RULES[arm])
            self.assertTrue(any("not every stage ran on Core ML" in e for e in errors), (arm, errors))

    def test_routes_per_arm(self):
        r = self.row(status_file("ready", "cached"))
        errors = bench.row_errors("warm_prebuilt", r, **bench.ARM_RULES["warm_prebuilt"])
        self.assertTrue(any("expected prebuilt" in e for e in errors), errors)

    def test_power_samples_and_baseline(self):
        r = self.row(status_file("disabled", "none"), labels="ggml", power="battery")
        self.assertTrue(any("not AC" in e for e in bench.row_errors("metal", r, **bench.ARM_RULES["metal"])))
        r = self.row(status_file("disabled", "none"), labels="ggml", runs=0)
        self.assertTrue(any("timed calls" in e for e in bench.row_errors("metal", r, **bench.ARM_RULES["metal"])))
        r = self.row(status_file("ready", "cached"), labels="coreml-ane")
        self.assertTrue(any("used Core ML" in e for e in bench.row_errors("metal", r, **bench.ARM_RULES["metal"])))
        r = self.row(status_file("disabled", "none"), labels="ggml")
        r["compiler_idle"] = False
        self.assertTrue(any("did not go idle" in e for e in bench.row_errors("metal", r, **bench.ARM_RULES["metal"])))

    def summary_of(self, rows):
        keys = ("first_call_ms", "coreml_stages_ms")
        out = {}
        for arm in {r["arm"] for r in rows}:
            out[arm] = {k: bench.stats([r for r in rows if r["arm"] == arm], k) for k in keys}
        return out

    def test_missing_comparisons_fail(self):
        rows = [dict(arm="metal", tag="m", first_call_ms=100.0, work={"a": 1}, power="ac", errors=[])]
        v = bench.verdict_of(self.summary_of(rows), rows, {"metal": 1}, ["metal", "cold_generate", "warm"])
        self.assertFalse(v["pass"])
        self.assertIn("no cold_generate vs Metal comparison", v["errors"])
        self.assertIn("no warm generated vs prebuilt comparison", v["errors"])

    def test_metal_and_cold_runs_alternate(self):
        order = bench.run_order(bench.arm_counts({}, bench.ARMS, 2))
        self.assertEqual(order[:6], [("metal", 0), ("cold_prebuilt", 0), ("cold_generate", 0),
                                     ("metal", 1), ("cold_prebuilt", 1), ("cold_generate", 1)])
        self.assertEqual(order[6:], [("time_to_ready", 0)])
        self.assertEqual(bench.run_order({"metal": 2, "cold_generate": 2}),
                         [("metal", 0), ("cold_generate", 0), ("metal", 1), ("cold_generate", 1)])
        self.assertEqual(bench.run_order({"warm": 3}), [])
        # An arm with fewer runs sits out the last rounds.
        self.assertEqual(bench.run_order({"metal": 3, "cold_generate": 2}),
                         [("metal", 0), ("cold_generate", 0), ("metal", 1), ("cold_generate", 1), ("metal", 2)])

    def test_run_counts_come_from_the_manifest(self):
        pinned = {"metal": 4, "cold_generate": 3, "warm": 2, "voice_sha256": "x"}
        self.assertEqual(bench.arm_counts(pinned, ["metal", "cold_generate", "warm"], None),
                         {"metal": 4, "cold_generate": 3, "warm": 2})
        self.assertEqual(bench.arm_counts(pinned, ["metal", "warm"], 6), {"metal": 6, "warm": 3})
        with self.assertRaises(SystemExit):
            bench.arm_counts(pinned, ["metal", "time_to_ready"], None)

    def test_verdict(self):
        def r(arm, first, stages=None, work=None, errors=()):
            return dict(arm=arm, tag=arm, first_call_ms=first, coreml_stages_ms=stages, work=work or {"a": 1},
                        power="ac", errors=list(errors))
        rows = [r("metal", 100.0), r("cold_generate", 104.0), r("warm_generated", 50.0, 20.0),
                r("warm_prebuilt", 50.0, 19.5)]
        counts = {"metal": 1, "cold_generate": 1, "warm_generated": 1, "warm_prebuilt": 1}
        arms = ["metal", "cold_generate", "warm"]
        self.assertTrue(bench.verdict_of(self.summary_of(rows), rows, counts, arms)["pass"])
        slow = rows[:1] + [r("cold_generate", 106.0)] + rows[2:]
        self.assertFalse(bench.verdict_of(self.summary_of(slow), slow, counts, arms)["pass"])
        bad = rows[:3] + [r("warm_prebuilt", 50.0, 19.5, errors=["hift is failed"])]
        self.assertFalse(bench.verdict_of(self.summary_of(bad), bad, counts, arms)["pass"])
        other = rows[:3] + [r("warm_prebuilt", 50.0, 19.5, work={"a": 2})]
        self.assertFalse(bench.verdict_of(self.summary_of(other), other, counts, arms)["pass"])
        short = rows[:3]
        v = bench.verdict_of(self.summary_of(short), short, counts, arms)
        self.assertFalse(v["pass"])
        self.assertIn("warm_prebuilt: 0 of 1 runs", v["errors"])


if __name__ == "__main__":
    unittest.main()
