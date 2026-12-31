"""Execute Just recipes against recorders to verify exact argument boundaries."""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
  with tempfile.TemporaryDirectory(prefix="just arguments ") as temporary:
    root = Path(temporary)
    shutil.copy2(ROOT / "justfile", root / "justfile")
    recorder = root / 'executor "quoted"'
    recorder.write_text(
      f"#!{sys.executable}\n"
      + """
import json, os, sys
if sys.argv[1:] != ['--print']:
  with open(os.environ['ARGUMENT_LOG'], 'a') as log:
    log.write(json.dumps(sys.argv[1:]) + '\\n')
if sys.argv[-1:] == ['--print']:
  print(os.environ['PYTHON_RECORDER'])
  sys.exit(0)
if os.environ.get('ENV_LOG'):
  with open(os.environ['ENV_LOG'], 'a') as log:
    log.write(json.dumps(os.environ.get('PYTHONUTF8')) + '\\n')
"""
    )
    recorder.chmod(0o755)
    source = (root / "justfile").read_text()
    scripts = set(re.findall(r"scripts/[\w/.-]+\.(?:sh|py)", source))
    for name in scripts | {"bin/cargo", "bin/gh", "bin/gungraun-runner", "bin/valgrind"}:
      path = root / name
      path.parent.mkdir(parents=True, exist_ok=True)
      path.symlink_to(recorder)
    log = root / "arguments.jsonl"
    env = {key: value for key, value in os.environ.items() if key not in ("BASH_ENV", "ENV") and not key.startswith("BASH_FUNC_")}
    env.update(DEV_MACHINE_BIN=str(recorder), PYTHON_RECORDER=str(recorder), ARGUMENT_LOG=str(log), PATH=str(root / "bin") + os.pathsep + os.environ["PATH"])
    words = ["two words", "single'quote", 'double"quote', r"^(foo|bar)\s+[0-9].*$", "$(touch SHOULD_NOT_EXIST)", "`touch ALSO_NOT`", "*", ""]

    def run(recipe, args, expected):
      log.write_text("")
      result = subprocess.run(["just", "--justfile", str(root / "justfile"), recipe, *args], check=False, cwd=root, env=env, text=True, capture_output=True, timeout=20)
      assert result.returncode == 0, (recipe, result.stderr)
      actual = [json.loads(line) for line in log.read_text().splitlines()]
      assert actual == expected, (recipe, actual, expected)
      assert not (root / "SHOULD_NOT_EXIST").exists() and not (root / "ALSO_NOT").exists()

    prefixes = {
      "_remote-cargo": ["--exec", "cargo"],
      "build": ["--exec", "cargo", "build", "--locked", "--workspace", "--all-targets", "--all-features"],
      "plan": ["rail", "plan", "--explain"],
      "test": [],
      "test-miri": [],
      "test-fuzz": [],
      "test-fuzz-asan": [],
      "test-provider-interop": ["scripts/test/provider_interop.py"],
      "test-provider-bogo": ["scripts/test/provider_bogo.py"],
      "bench-provider-scorecard": ["scripts/bench/provider_scorecard.py"],
      "bench-provider-resources": ["scripts/bench/provider_resources.py"],
      "bench-mldsa-tail": ["scripts/bench/mldsa_tail.py"],
      "bench-portable-aes": ["scripts/bench/portable_aes.py"],
      "bench-compare": ["scripts/bench/compare.py"],
      "ct-dudect": [],
      "ct-artifacts": [],
      "ct-full": ["scripts/ct/full.py"],
      "ct-binsec": ["scripts/ct/binsec.py"],
      "ct-replay": ["scripts/ct/replay.py"],
      "ct-validate": ["scripts/ct/validate.py"],
      "ct-renew": ["scripts/ct/renew_waivers.py"],
      "stack-frames": ["scripts/stack/frames.py"],
      "stack-budgets": ["scripts/stack/frames.py", "--whole-calls", "all", "--all-configurations", "--write-budgets", ".config/stack-budgets.json"],
      "stack-residue": ["scripts/stack/residue.py"],
      "stack-allowances": ["scripts/stack/painted.py", "edges"],
      "stack-worker": ["scripts/stack/painted.py", "worker"],
      "stack-debug-frames": ["scripts/stack/painted.py", "library"],
      "bench": ["scripts/bench/bounded.py", "--bench"],
      "bench-storage-record": [
        "scripts/bench/bounded.py",
        "scripts/lib/toolchain.sh",
        "--exec",
        "cargo",
        "bench",
        "--locked",
        "-p",
        "rscrypto",
        "--no-default-features",
        "--features",
        "std,aegis256,xchacha20poly1305,blake3,nightly",
        "--bench",
        "storage_record",
        "--",
      ],
      "bench-structural": [
        "scripts/bench/bounded.py",
        "scripts/lib/toolchain.sh",
        "--exec",
        "cargo",
        "bench",
        "--locked",
        "--profile",
        "bench",
        "--features",
        "checksums,sha2,blake3,nightly",
        "--bench",
        "structural",
      ],
      "profile": ["scripts/bench/bounded.py", str(recorder), "scripts/bench/runner.py", "profile"],
      "perf-codegen": ["scripts/bench/runner.py", "codegen"],
      "perf-llvm-lines": ["scripts/bench/runner.py", "llvm-lines"],
    }
    for recipe, prefix in prefixes.items():
      run(recipe, words, [[*prefix, *words]])
      if recipe not in ("perf-codegen", "perf-llvm-lines"):
        run(recipe, [], [prefix])
    for recipe, operation in (("ssh", "ssh"), ("ssh-create", "create"), ("ssh-just", "just")):
      run(recipe, words, [[operation, "rscrypto", *words]])
      run(recipe, [words[0]], [[operation, "rscrypto", words[0]]])
    run("ssh-cargo", words, [["just", "rscrypto", words[0], "_remote-cargo", *words[1:]]])
    for recipe, operation in (("ssh-check", "ssh"), ("ssh-preflight", "preflight"), ("ssh-start", "start"), ("ssh-deallocate", "deallocate"), ("ssh-kill", "kill")):
      run(recipe, [words[2]], [[operation, "rscrypto", words[2], *(["--check"] if recipe == "ssh-check" else [])]])
    run("ssh-status", [], [["status", "rscrypto"]])
    run("ssh-status", [words[2]], [["status", "rscrypto", words[2]]])
    run("ssh-bootstrap", [words[2]], [["bootstrap", "rscrypto", words[2]]])
    run(
      "ssh-collect-bench",
      words[:3],
      [["just", "rscrypto", words[0], "bench-export", "benchmark_results/criterion/" + words[1]], ["collect-results", "rscrypto", words[0], "criterion", *words[1:3]]],
    )
    run("bench-export", [words[2]], [["scripts/bench/runner.py", "export", words[2]]])
    release = ["scripts/release/release.py"]
    run("qualify-release", [], [[*release, "qualify"]])
    run("release-check", [words[0]], [[*release, "preview", words[0]]])
    run("release", [words[0]], [[*release, "publish", words[0]]])
    # Benchmark and profile runners print Criterion change lines (U+2212). Windows consoles
    # default to a legacy code page, so these recipes run every Python process in UTF-8 mode.
    env_log = root / "env.jsonl"
    env["ENV_LOG"] = str(env_log)
    for recipe in ("bench", "bench-structural", "profile"):
      env_log.write_text("")
      run(recipe, [], [prefixes[recipe]])
      assert env_log.read_text().splitlines() == ['"1"'], (recipe, env_log.read_text())
    env.pop("ENV_LOG")
    env.pop("HOME", None)
    # `check` runs check.sh, dependency policy, every script test outside scripts/ct, `ct-test`, then the ct.toml check.
    tests = sorted(name for name in scripts if name.endswith("_test.py") and not name.startswith("scripts/ct/"))
    manifest = ["scripts/ct/validate.py", "--manifest-only"]
    run("check", [], [["check"], [], ["--group", "tooling", "--print"], *(["-X", "utf8", test] for test in tests), [], manifest])
    covered = set(prefixes) | {"ssh", "ssh-create", "ssh-just", "ssh-cargo"}
    assert set(re.findall(r"^([\w-]+).*\*args:", source, re.MULTILINE)) == covered
  print("Just argument forwarding regressions passed")


if __name__ == "__main__":
  main()
