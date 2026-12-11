import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile


def check_benchmark_output(bench, archs, directory):
    subprocess.run([archs, "-a", "^llama$", "-s", "1234", "-o", directory], check=True)
    model = str(Path(directory) / "llama-dense.gguf")
    args = [bench, "-m", model, "-dev", "none", "-p", "1", "-n", "0", "-b", "1", "-ub", "1", "-t", "1", "-r", "1", "--no-warmup"]
    maximum = 2**31 - 1
    ranges = {
        str(maximum): [maximum],
        f"{maximum - 4}-{maximum}+2": [maximum - 4, maximum - 2, maximum],
        f"{maximum - 1}-{maximum}*2": [maximum - 1],
    }
    for expression, expected in ranges.items():
        output = subprocess.check_output(args + ["-o", "jsonl", "-ngl", expression], text=True)
        assert [json.loads(row)["n_gpu_layers"] for row in output.splitlines()] == expected, expression

    sql = subprocess.check_output(args + ["-o", "sql"], text=True)
    schema, rows = sql.split(");", 1)
    legacy_schema = "\n".join(line for line in schema.splitlines() if not line.strip().startswith("moe_cache_mib "))
    with sqlite3.connect(":memory:") as legacy:
        legacy.executescript(legacy_schema + ");" + rows)
        legacy.executescript(sql)
        assert legacy.execute("SELECT COUNT(*) FROM llama_bench").fetchone() == (2,)
        legacy.execute("ALTER TABLE llama_bench ADD COLUMN moe_cache_mib INTEGER NOT NULL DEFAULT 0")
        legacy.executescript(sql)
        assert legacy.execute("SELECT moe_cache_mib FROM llama_bench").fetchall() == [(0,), (0,), (0,)]
    with sqlite3.connect(":memory:") as fresh:
        fresh.executescript(sql)
        assert fresh.execute("SELECT moe_cache_mib FROM llama_bench").fetchone() == (0,)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="llama-bench-output-") as directory:
        check_benchmark_output(*sys.argv[1:], directory)
