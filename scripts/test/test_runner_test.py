"""Verify Nextest forwarding, repository policy, and fail-closed planning."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
  with tempfile.TemporaryDirectory() as temporary:
    root = Path(temporary)
    for name in (
      "scripts/test/test.sh",
      "scripts/test/test-miri.sh",
      "scripts/lib/libtest.sh",
      "scripts/lib/python.sh",
      "scripts/lib/rail-plan.sh",
      "scripts/lib/workspace_features.py",
      "Cargo.toml",
      "rscrypto-rustls/Cargo.toml",
    ):
      path = root / name
      path.parent.mkdir(parents=True, exist_ok=True)
      shutil.copy2(ROOT / name, path)
    toolchain = root / "scripts/lib/toolchain.sh"
    toolchain.write_text("#!/bin/sh\necho fixture-toolchain\n")
    toolchain.chmod(0o755)
    binary = root / "bin"
    binary.mkdir()
    for name in ("awk", "bash", "cat", "dirname", "jq", "mktemp", "rm"):
      executable = shutil.which(name)
      assert executable, name
      (binary / name).symlink_to(executable)
    cargo = binary / "cargo"
    cargo.write_text(
      f"#!{sys.executable}\n"
      + """
import json, os, sys
args = sys.argv[1:]
with open(os.environ['TEST_LOG'], 'a') as log:
  log.write(json.dumps({'args': args, 'threads': os.environ.get('NEXTEST_TEST_THREADS')}) + '\\n')
if args[:2] == ['rail', 'plan']:
  if os.environ.get('PLAN_FAIL'): sys.exit(23)
  if '--json' in args:
    state = os.environ.get('PLAN_STATE', 'required')
    selection = {'kind': os.environ.get('PLAN_SCOPE', 'packages'), 'cargo_args': json.loads(os.environ.get('PLAN_ARGS', '["-p", "rscrypto"]'))}
    row = {'state': state, 'scope': {'kind': 'cargo', 'selection': selection}}
    print(json.dumps({'plan_contract_version': 9, 'identity': 'plan-v9:sha256:fixture', 'required': [],
                      'work': {'cargo.test': row, 'cargo.doctest': row}}))
else:
  if args[:2] == ['miri', 'test']: print(os.environ['MIRI_REPORT'])
  sys.exit(int(os.environ.get('RUN_EXIT', '0')))
"""
    )
    cargo.chmod(0o755)
    nextest = binary / "cargo-nextest"
    nextest.symlink_to(cargo)
    log = root / "log.jsonl"
    env = {key: value for key, value in os.environ.items() if key not in ("BASH_ENV", "ENV") and not key.startswith(("BASH_FUNC_", "RSCRYPTO_", "RAIL_", "NEXTEST_"))}
    env.update(PATH=str(binary), PYTHON=sys.executable, TEST_LOG=str(log))

    def run(args, script="test.sh", **extra):
      log.write_text("")
      result = subprocess.run(["bash", str(root / "scripts/test" / script), *args], check=False, cwd=root, env={**env, **extra}, capture_output=True, text=True, timeout=20)
      rows = [json.loads(line) for line in log.read_text().splitlines()]
      return result, rows

    # libtest returns success even if a filter selects no tests.
    for scope, passed, ignored, cargo_status, status in (
      ("--focused", 0, 0, 0, 1),
      ("--rsa", 2, 0, 0, 1),
      ("--rsa", 3, 1, 0, 1),
      ("--rsa", 4, 0, 0, 1),
      ("--rsa", 3, 0, 0, 0),
      ("--rsa", 3, 0, 23, 23),
    ):
      report = f"test result: ok. {passed} passed; 0 failed; {ignored} ignored; 0 measured; 7 filtered out"
      result, rows = run([scope], script="test-miri.sh", MIRI_REPORT=report, RUN_EXIT=str(cargo_status))
      assert result.returncode == status and len(rows) == 1, (result, rows)

    complete = "test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out"
    for report, status in ((complete, 0), (complete.replace("0 filtered", "1 filtered"), 1), (complete + "\n" + complete, 1)):
      result, rows = run(["--all"], script="test-miri.sh", MIRI_REPORT=report)
      assert result.returncode == status and len(rows) == 1, (result, rows)

    forwarded = ["--release", "--no-run", "--test", "two words", "-E", r"test(/foo|bar/)", "--test-threads", "3", "--", "--skip", "quote'and\"space", "--exact", "test name"]
    result, rows = run(["--portable", "--", *forwarded], RSCRYPTO_TEST_THREADS="1")
    assert result.returncode == 0, result.stderr
    assert len(rows) == 1 and rows[0]["args"][:2] == ["nextest", "run"], rows
    assert rows[0]["args"][-len(forwarded) :] == forwarded, rows
    assert "--all-features" in rows[0]["args"] and rows[0]["threads"] == "1"
    assert not any(row["args"][0] == "test" for row in rows)
    for args in (["--no-run"], ["--lib", "name"], ["--", "--", "--skip", "slow"], ["--", ""]):
      result, rows = run(args)
      assert result.returncode == 0 and len(rows) == 1, (args, result.stderr, rows)
      expected = args[1:] if args[0] == "--" else args
      assert rows[0]["args"][-len(expected) :] == expected, rows
      features = rows[0]["args"][rows[0]["args"].index("--features") + 1].split(",")
      assert not any(feature.endswith("/portable-only") for feature in features)
      assert {"rscrypto/hkdf", "rscrypto-rustls/hkdf", "rscrypto-rustls/ml-dsa"} <= set(features)

    # Explicit package selection replaces the wrapper's workspace scope. Native
    # features keep only selected packages and their workspace dependencies,
    # because Cargo rejects features of packages the selection cannot reach.
    def native(args):
      return {feature.split("/")[0] for feature in args[args.index("--features") + 1].split(",")}

    for args, packages in (
      (["--", "-p", "rscrypto-rustls", "--lib"], {"rscrypto", "rscrypto-rustls"}),
      (["--release", "--", "-p", "rscrypto", "--lib", "hmac_sha"], {"rscrypto"}),
      (["--", "-prscrypto", "--lib"], {"rscrypto"}),
      (["--", "--package=rscrypto", "--lib"], {"rscrypto"}),
      (["--all", "--release", "-p", "rscrypto-rustls"], {"rscrypto", "rscrypto-rustls"}),
    ):
      result, rows = run(args)
      assert result.returncode == 0 and len(rows) == 1, (args, result.stderr, rows)
      assert "--workspace" not in rows[0]["args"], (args, rows)
      assert native(rows[0]["args"]) == packages, (args, rows)
    for args in (["--", "--exclude", "rscrypto-rustls", "--lib"], ["--", "--exclude=rscrypto-rustls"]):
      result, rows = run(args)
      assert result.returncode == 0 and len(rows) == 1, (args, result.stderr, rows)
      assert rows[0]["args"].count("--workspace") == 1 and native(rows[0]["args"]) == {"rscrypto"}, rows
    result, rows = run(["--", "--workspace", "--exclude", "rscrypto-rustls"])
    assert result.returncode == 0 and rows[0]["args"].count("--workspace") == 1, (result.stderr, rows)
    result, rows = run(["--portable", "--", "-p", "rscrypto", "--lib"])
    assert result.returncode == 0 and "--workspace" not in rows[0]["args"] and "--all-features" in rows[0]["args"]
    # Arguments after libtest's separator are test filters, not package selection.
    result, rows = run(["--", "--lib", "--", "-p"])
    assert result.returncode == 0 and "--workspace" in rows[0]["args"], (result.stderr, rows)
    for args in (["--", "-p", "rscrypto", "--exclude", "rscrypto-rustls"], ["--", "-p", "unknown"], ["--", "-p"]):
      result, rows = run(args)
      assert result.returncode == 2 and not rows, (args, result.stderr, rows)
    result, rows = run([])
    assert result.returncode == 0, result.stderr
    plan_rows = [row for row in rows if row["args"][:2] == ["rail", "plan"]]
    assert len(plan_rows) == 2 and plan_rows[1]["args"][-2:] == ["--verify", "-"], plan_rows
    runners = [row["args"] for row in rows if row["args"][0] != "rail"]
    assert len(runners) == 2 and runners[0][:2] == ["nextest", "run"] and "--doc" in runners[1]
    assert all("-p" in args and "rscrypto" in args for args in runners)
    result, rows = run([], PLAN_SCOPE="workspace")
    assert result.returncode == 0, result.stderr
    assert all("--workspace" in row["args"] for row in rows if row["args"][0] != "rail")
    result, rows = run([], PLAN_ARGS=json.dumps(["-p", "rscrypto-rustls"]))
    assert result.returncode == 0, result.stderr
    assert all("rscrypto-rustls" in row["args"] for row in rows if row["args"][0] != "rail")
    result, rows = run(["--all"], RSCRYPTO_TEST_THREADS="1")
    assert result.returncode == 0 and len(rows) == 2
    assert all("--workspace" in row["args"] for row in rows)
    assert rows[0]["threads"] == "1"
    assert "Dispatch profile: production-auto" in result.stdout
    for feature_args in (["--all-features"], ["--features", "portable-only"], ["--features=portable-only"], ["-F", "portable-only"], ["-Fportable-only"]):
      result, rows = run(["--native", "--", *feature_args])
      assert result.returncode == 2 and not rows, (feature_args, result.stderr, rows)
      assert "Cargo feature selection must use the repository dispatch profile" in result.stderr
    for dispatch in ("--native", "--portable"):
      result, rows = run(["--all", "--release", dispatch], PLAN_FAIL="1")
      assert result.returncode == 0 and len(rows) == 2, (result.stderr, rows)
      assert all("--release" in row["args"] for row in rows)
      assert "--doc" in rows[1]["args"]
    result, rows = run([], PLAN_STATE="skipped")
    assert result.returncode == 0 and all(row["args"][0] == "rail" for row in rows)
    for invalid in ({"PLAN_SCOPE": "unknown"}, {"PLAN_ARGS": "[]"}, {"PLAN_ARGS": json.dumps(["-p", "a\0b"])}):
      result, rows = run([], **invalid)
      assert result.returncode == 2 and all(row["args"][0] == "rail" for row in rows)
    result, rows = run([], PLAN_FAIL="1")
    assert result.returncode != 0 and all(row["args"][0] == "rail" for row in rows)
    result, rows = run(["--all"], RUN_EXIT="31")
    assert result.returncode == 31 and len(rows) == 1
    result, rows = run(["--all"], RSCRYPTO_SKIP_DOCTESTS="1")
    assert result.returncode == 0 and len(rows) == 1
    nextest.unlink()
    result, rows = run(["--all"])
    assert result.returncode == 127 and not rows
    assert "cargo-nextest is required" in result.stderr
  print("Test runner regressions passed")


if __name__ == "__main__":
  main()
