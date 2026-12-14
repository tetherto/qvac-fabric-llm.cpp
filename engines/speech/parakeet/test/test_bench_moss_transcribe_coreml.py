#!/usr/bin/env python3
"""The MOSS-Transcribe Core ML benchmark driver's rules, without a model:
every run's ggml baseline must be Metal, the cold gate compares the full
first call (construction + transcription), and a session runs every case of
the benchmark protocol (time-to-ready, primed cached startup on one identity,
in-memory calls, alternating warm processes)."""
import importlib.util
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "bench-moss-transcribe-coreml.py"
spec = importlib.util.spec_from_file_location("bench_moss", SCRIPT)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)

COUNTS = {"metal": 10, "cold_generate": 10, "time_to_ready": 5, "cached_startup": 5, "in_memory_ready": 5,
          "warm_processes": 5}


def report(mode, construct, first, device="MTL0", in_memory=5):
    return {"mode": mode, "ggml_device": device, "construct_ms": construct, "first_call_ms": first,
            "total_ms": construct + first, "ready_ms": construct + first, "in_memory_ms": [400.0] * in_memory,
            "deferred_ms": 0.0, "phys_footprint_peak": 1 << 30, "max_rss": 1 << 30,
            "fit_route": "none" if mode == "metal" else "generate", "fit_disabled_reason": ""}


class Driver(unittest.TestCase):
    def test_baseline_must_be_metal(self):
        self.assertIsNone(bench.check_report("metal", report("metal", 300, 2700)))
        self.assertIn("not Metal", bench.check_report("metal", report("metal", 300, 2700, device="CPU")))
        self.assertIn("not Metal", bench.check_report("generate", report("generate", 300, 2700, device="CPU")))
        row = "| MOSS-Transcribe encoder | one 30 s window | {} | 950.0 ms | 390.0 ms | 2.44x | 0.999600 | coreml-ane |"
        self.assertEqual(bench.warm_row(row.format("MTL0"))["coreml_ms"], 390.0)
        with self.assertRaises(SystemExit):
            bench.warm_row(row.format("CPU"))

    def test_memory_degrade_does_not_count(self):
        degraded = report("generate", 300, 2700)
        degraded["fit_disabled_reason"] = "memory"
        self.assertIsNotNone(bench.check_report("generate", degraded))

    def session(self, generate_construct=300):
        calls = []

        def first_call(mode, host_key, cache_key):
            calls.append((mode, host_key, cache_key))
            construct = generate_construct if mode == "generate" else 300
            return report(mode, construct, 2600 if mode == "generate" else 2700)

        def warm(which):
            calls.append(("warm", which, None))
            return {"coreml_ms": 390.0 if which == "generated" else 391.0}

        runs, warm_runs = bench.session(COUNTS, first_call, warm)
        return calls, runs, warm_runs

    def test_gate_is_the_full_first_call(self):
        # The transcription alone is faster than Metal's, but a cold compile
        # moved into construction makes the whole call 1.2x Metal's.
        _, runs, warm_runs = self.session(generate_construct=1000)
        s = bench.summarize(runs, warm_runs, 5)
        self.assertLess(s["first_call_transcription_ratio"], 1.0)
        self.assertAlmostEqual(s["first_call_ratio"], 3600 / 3000)
        self.assertFalse(s["pass"])
        _, runs, warm_runs = self.session()
        self.assertTrue(bench.summarize(runs, warm_runs, 5)["pass"])

    def test_every_protocol_case(self):
        calls, runs, warm_runs = self.session()
        self.assertEqual({m: len(r) for m, r in runs.items()},
                         {"metal": 10, "generate": 10, "ready": 5, "prime": 1, "cached": 5})
        # Cold and time-to-ready runs each take a fresh identity.
        for mode in ("metal", "generate", "ready"):
            self.assertTrue(all(host is None for m, host, _ in calls if m == mode))
        # The cached startups follow the priming process on its identity and cache.
        prime = calls.index(("prime", "primed", "primed"))
        cached = [i for i, c in enumerate(calls) if c[0] == "cached"]
        self.assertEqual(len(cached), 5)
        self.assertTrue(all(i > prime and calls[i] == ("cached", "primed", "primed") for i in cached))
        # The warm processes alternate between the two encoders, five each.
        order = [which for m, which, _ in calls if m == "warm"]
        self.assertEqual(order, ["generated", "prebuilt", "prebuilt", "generated"] * 2 + ["generated", "prebuilt"])
        self.assertEqual(len(warm_runs["generated"]), 5)
        s = bench.summarize(runs, warm_runs, 5)
        self.assertEqual(len(s["in_memory"]["ms"]), 50)
        self.assertAlmostEqual(s["warm_ratio"], 390.0 / 391.0)

    def test_in_memory_runs_are_kept(self):
        _, runs, warm_runs = self.session()
        runs["generate"][3]["in_memory_ms"] = [400.0] * 2
        self.assertFalse(bench.summarize(runs, warm_runs, 5)["pass"])


if __name__ == "__main__":
    unittest.main()
