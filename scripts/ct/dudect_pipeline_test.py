#!/usr/bin/env -S uv run python
"""Exercise shared preparation and isolated measurements through CT orchestration."""

import json
import io
from contextlib import redirect_stdout, redirect_stderr
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import full
from manifest import dudect_confirmation_policy
from dudect_report import write_report


# The source identity the fixture preparation records, as `dudect_report` does.
SOURCE = {"commit": "fixture", "sha256": "fixture"}
# Confirm at four times the samples; review passes within 25% of the threshold.
CONFIRMATION = (4, 0.75)


def main():
  repository = Path(__file__).resolve().parents[2]
  with tempfile.TemporaryDirectory() as temporary:
    root = Path(temporary)
    runner = root / "runner.py"
    runner.write_text(f"#!{sys.executable}\n" + '''
import os, sys
from pathlib import Path
assert sys.argv[1:] == ['--test-threads=1', '--ignored', '--exact', 'ct_tests::dudect::measure', '--nocapture']
name = os.environ['RSCRYPTO_CT_DUDECT_FILTER']
seed = os.environ.get('RSCRYPTO_CT_DUDECT_SEED', '')
csv = Path(os.environ['RSCRYPTO_CT_DUDECT_OUT'])
with Path('executions').open('a') as log:
  log.write(name + '\\n')
with Path('seeds').open('a') as log:
  log.write(seed + '\\n')
mode = Path('mode').read_text()
if mode == 'failure':
  sys.exit(1)
if mode == 'missing':
  sys.exit(0)
if mode == 'partial':
  csv.write_text('benchname,sequence,class,runtime_ns\\n' + name + ',0,')
  sys.exit(0)
name = 'manifest_' + name
count = int(os.environ['RSCRYPTO_CT_DUDECT_SAMPLES'])
csv.write_text('benchname,sequence,class,runtime_ns\\n' + ''.join(
  f'{name},{i},{i % 2},100\\n' for i in range(count)))
runs = Path('runs-' + name)
attempt = int(runs.read_text()) + 1 if runs.exists() else 1
runs.write_text(str(attempt))
t = {'timing': '+20.00', 'noise': '+20.00' if attempt == 1 else '+1.00',
     'near': '+8.00' if attempt == 1 else '+1.00', 'near-leak': '+8.00' if attempt == 1 else '+16.00'}.get(mode, '+1.00')
print('timer tick ' + ('50' if mode == 'coarse' else '1') + ' ns')
print(f'bench {name} ... : n == +0.01M, max t = {t}, max tau = +0.01, (5/tau)^2 = 250000')
print(f'bench {name} timed 1 calls per sample')
''')
    runner.chmod(0o755)
    executable = runner
    if os.name == "nt":
      executable = root / "runner.cmd"
      executable.write_text(f'@"{sys.executable}" "{runner}" %*\n')
    (root / "runner-path").write_text(executable.name)
    cases = [
      {"name": "manifest_" + name, "filter": name, "primitive": "fixture", "samples": 4}
      for name in ("alpha", "beta")
    ]
    prep = root / "prepare.py"
    prep.write_text('''
import hashlib, json, shutil, sys
from pathlib import Path
with Path('preparations').open('a') as log:
  log.write('prepare\\n')
if Path('mode').read_text() == 'prepare-fail':
  sys.exit(2)
shared = Path(sys.argv[sys.argv.index('--shared-dir') + 1])
shared.mkdir()
executable = Path('runner-path').read_text()
binary = shared / executable
shutil.copy2(executable, binary)
metadata = {'binary': {'path': str(binary), 'sha256': hashlib.sha256(binary.read_bytes()).hexdigest()},
            'source': {'commit': 'fixture', 'sha256': 'fixture'}}
manifest = {'manifest_' + name: {'primitive': 'fixture', 'gate': 'required', 'left_class': 'left', 'right_class': 'right'} for name in ('alpha', 'beta')}
(shared / 'prepared.json').write_text(json.dumps({'metadata': metadata, 'manifest_cases': manifest, 'min_median_ticks': 100}))
''')

    def invoke(mode):
      (root / "mode").write_text(mode)
      for counter in root.glob("runs-*"):
        counter.unlink()
      with patch.object(full, "shell_script", return_value=[sys.executable, str(prep)]), patch.object(
        full, "python_script", return_value=[sys.executable, str(repository / "scripts/ct/dudect_execute.py")],
      ):
        return full.run_dudect_cases(root, root / "out", root / "logs", "fixture", "release", cases, 10.0, 10, SOURCE, CONFIRMATION)

    run, preparation, rows = invoke("success")
    assert preparation.status == "pass"
    assert [row["status"] for row in rows] == ["pass", "pass"], rows
    assert (root / "preparations").read_text().splitlines() == ["prepare"]
    assert (root / "executions").read_text().splitlines() == ["alpha", "beta"]
    assert rows[0]["binary"] == rows[1]["binary"]
    for row in rows:
      assert Path(row["report"]).parent.name.startswith(row["name"] + "-")
      assert {item["name"] for item in row["artifacts"]} == {"dudect-report.json", "dudect-raw.csv", "dudect.stdout.txt"}
    snapshot = {str(path): path.read_bytes() for path in run.rglob('*') if path.is_file()}
    for mode in ("failure", "missing", "partial"):
      console = io.StringIO()
      with redirect_stdout(console), redirect_stderr(console):
        new_run, _, failed = invoke(mode)
      assert new_run != run
      assert len(failed) == 1, "stop before later cases after a failed measurement"
      assert all(row["status"] == "tooling-fail" for row in failed), failed
      assert all(row["report"] is None for row in failed)
      assert "manifest_alpha: tooling-fail" in console.getvalue()
      assert "Missing or invalid current DudeCT report" in console.getvalue()
      if mode == "failure":
        assert "DudeCT measurement command failed: exit 1" in console.getvalue()
    _, failed_preparation, failed = invoke("prepare-fail")
    assert failed_preparation.status == "fail" and not failed
    assert len((root / "executions").read_text().splitlines()) == 5
    (root / "mode").write_text("success")
    with patch.object(full, "python_script", return_value=[sys.executable, str(repository / "scripts/ct/dudect_execute.py")]):
      timed_out = full.dudect_case_result(root, root / "logs", 4, 10.0, cases[0], 0, run / "shared/prepared.json", SOURCE)
    assert timed_out["status"] == "timeout" and timed_out["report"] is None
    assert all(Path(path).read_bytes() == data for path, data in snapshot.items())
    interrupted = root / "interrupted.json"
    with patch.object(Path, "replace", side_effect=OSError("interrupted publication")):
      try:
        write_report(interrupted, {"cases": [{"status": "pass"}]})
      except OSError:
        pass
      else:
        raise AssertionError("interrupted report unexpectedly published")
    assert not interrupted.exists()
    records = full.collect_artifact_records((root / "out").resolve(), run)
    assert len([record for record in records if Path(record["path"]).name == executable.name]) == 1
    assert all(str(run.relative_to((root / 'out').resolve())) in record['path'] for record in records)
    preparations_before = (root / 'preparations').read_bytes()
    with patch.object(full, 'shell_script', side_effect=AssertionError('transferred binary must not rebuild')), \
         patch.object(full, 'python_script', return_value=[sys.executable, str(repository / 'scripts/ct/dudect_execute.py')]):
      transferred_run, transferred_preparation, transferred_rows = full.run_dudect_cases(
        root, root / 'out', root / 'logs', 'fixture', 'release', cases, 10.0, 10, SOURCE, CONFIRMATION,
        transferred=run / 'shared/prepared.json')
    assert transferred_run == run
    assert transferred_preparation.status == 'pass'
    assert [row['status'] for row in transferred_rows] == ['pass', 'pass']
    assert transferred_rows[0]['binary'] == rows[0]['binary']
    assert (root / 'preparations').read_bytes() == preparations_before
    console = io.StringIO()
    with redirect_stdout(console), redirect_stderr(console):
      _, _, failed = invoke("timing")
    # A screening failure is final: no confirmation runs, so none can replace it.
    assert len(failed) == 1 and failed[0]["status"] == "fail"
    assert failed[0]["requested_samples"] == 4 and failed[0].get("screening") is None
    assert "manifest_alpha: fail" in console.getvalue() and "confirming" not in console.getvalue()
    assert "tooling-fail" not in console.getvalue()
    findings, diagnostics = full.build_findings([], failed, [], [])
    assert [finding["kind"] for finding in findings] == ["dudect_failure"] and not diagnostics
    assert findings[0]["summary"].endswith("above the DudeCT threshold")
    with redirect_stdout(io.StringIO()):
      _, _, noisy = invoke("noise")
    assert [row["status"] for row in noisy] == ["fail"]

    # A median sample under the minimum timer ticks fails as inconclusive evidence.
    with redirect_stdout(io.StringIO()):
      _, _, coarse = invoke("coarse")
    assert len(coarse) == 1 and coarse[0]["status"] == "fail" and coarse[0]["resolution"] == "fail"
    assert coarse[0]["median_ticks"] == 2.0 and coarse[0]["timer_tick_ns"] == 50
    findings, _ = full.build_findings([], coarse, [], [])
    assert [finding["kind"] for finding in findings] == ["dudect_inconclusive"]
    assert "spans 2.0 timer ticks of 50 ns, fewer than 100" in findings[0]["summary"]

    # A pass within 25% of the threshold is measured again with a fresh seed, and both must pass.
    (root / "seeds").unlink()
    with redirect_stdout(io.StringIO()):
      _, _, near = invoke("near")
    assert [row["status"] for row in near] == ["pass", "pass"]
    assert all(row["confirmation_reason"] == "near-threshold" for row in near)
    seeds = (root / "seeds").read_text().splitlines()
    assert seeds[0] == "" and seeds[1].startswith("0x") and seeds[1] != seeds[3]
    findings, diagnostics = full.build_findings([], near, [], [])
    assert not findings and not diagnostics
    # The job summary shows every confirmation, including passes that left no diagnostic.
    summary = "\n".join(full.dudect_confirmation_lines(near))
    assert "| `manifest_alpha` | `near-threshold` | 8.0 (4) | 1.0 (16) | 10.0 | `pass` |" in summary
    assert full.dudect_confirmation_lines(rows) == []

    # A real difference that screening underestimated fails once it is measured with more samples.
    with redirect_stdout(io.StringIO()):
      _, _, leak = invoke("near-leak")
    assert len(leak) == 1 and leak[0]["status"] == "fail"
    assert leak[0]["screening"]["status"] == "pass" and leak[0]["confirmation_reason"] == "near-threshold"

    # Clear passes and diagnostic cases are not measured again.
    assert full.dudect_confirmation_reason({"status": "pass", "abs_max_t": 7.4, "threshold_abs_max_t": 10.0}, 0.75) is None
    assert full.dudect_confirmation_reason(
      {"gate": "diagnostic", "status": "diagnostic-fail", "abs_max_t": 30.0, "threshold_abs_max_t": 10.0}, 0.75
    ) is None


def test_utf8_child_process():
  with tempfile.TemporaryDirectory() as temporary:
    root = Path(temporary)
    (root / "source.rs").write_text("// Unicode arrow: \u2190\n", encoding="utf-8")
    (root / "probe.py").write_text(
      "import sys\nfrom pathlib import Path\nassert sys.flags.utf8_mode == 1\n"
      "assert '\\u2190' in Path('source.rs').read_text()\n", encoding="utf-8",
    )
    subprocess.run(full.python_script(root, "probe.py"), cwd=root, check=True,
                   env={**os.environ, "PYTHONUTF8": "0"})
    launcher = Path(__file__).resolve().parents[2] / "scripts/lib/python.sh"
    subprocess.run(["bash", str(launcher), str(root / "probe.py")], cwd=root, check=True,
                   env={**os.environ, "PYTHONUTF8": "0", "PYTHON": sys.executable})


def test_windows_shell_entry_paths():
  root = Path("C:/actions-runner/_work/rscrypto/rscrypto")
  with patch.object(full.os, "name", "nt"), patch.object(full.shutil, "which", return_value="C:/tools/git/bin/bash.exe"):
    assert full.shell_script(root, "scripts/ct/artifacts.sh", "--profile", "release") == [
      "C:/tools/git/bin/bash.exe", "scripts/ct/artifacts.sh", "--profile", "release",
    ]
    assert full.shell_script(root, "scripts/ct/dudect.sh", "--prepare-only") == [
      "C:/tools/git/bin/bash.exe", "scripts/ct/dudect.sh", "--prepare-only",
    ]


def test_proof_failure_stops_timing():
  with tempfile.TemporaryDirectory() as temporary:
    root = Path(temporary)
    def command(_root, _logs, name, args, **kwargs):
      failed = name == "ct-binsec"
      return full.CommandResult(name, args, "fail" if failed else "pass", int(failed),
                                "", "", "2026-01-01T00:00:00+00:00", "2026-01-01T00:00:00+00:00", 0)
    manifest = {"target": [{"name": "x86_64-unknown-linux-gnu", "binsec": "required", "memcheck": "required"}]}
    console = io.StringIO()
    summary = root / "step-summary.md"
    with redirect_stdout(console), patch.object(full, "__file__", str(root / "scripts/ct/full.py")), \
         patch.object(full, "load_toml", return_value=manifest), \
         patch.object(full, "host_target", return_value="x86_64-unknown-linux-gnu"), \
         patch.object(full.subprocess, "check_output", return_value="fixture") as selector, \
         patch.object(full, "run_command", side_effect=command), \
         patch.object(full, "run_dudect_cases") as timing, \
         patch.dict(os.environ, GITHUB_STEP_SUMMARY=str(summary)), patch.object(sys, "argv", ["full.py"]):
      assert full.main() == 1
      timing.assert_not_called()
      assert selector.call_args_list[0].args[0] == [sys.executable, "-X", "utf8", str(root.resolve() / "scripts/lib/toolchain.py")]
    report = json.loads((root / "target/ct/x86_64-unknown-linux-gnu/release/ct-report.json").read_text())
    assert report["status"] == "fail"
    steps = {step["name"]: step for step in report["steps"]}
    assert steps["ct-dudect"]["reason"] == "proof gate failed; timing was not started"
    assert steps["ct-memcheck"]["reason"] == "proof gate failed; Memcheck was not started"
    assert "ct-binsec failed before complete evidence" in console.getvalue()
    assert summary.read_text() == (root / "target/ct/x86_64-unknown-linux-gnu/release/ct-report.md").read_text()


def test_artifact_failure_reports_child_output():
  execute = full.run_command
  for failed_step in ("ct-artifacts", "ct-validate-artifacts", "ct-zeroization-sentinel"):
    with tempfile.TemporaryDirectory() as temporary:
      root = Path(temporary)
      def command(_root, logs, name, args, **kwargs):
        if name == failed_step:
          return execute(root, logs, name, [sys.executable, "-c",
                         "import sys; print('artifact build context'); "
                         "print('specific preparation error', file=sys.stderr); sys.exit(17)"])
        return full.CommandResult(name, args, "pass", 0, "", "",
                                  "2026-01-01T00:00:00+00:00", "2026-01-01T00:00:00+00:00", 0)
      manifest = {"target": [{"name": "x86_64-unknown-linux-gnu", "binsec": "required"}]}
      console = io.StringIO()
      with redirect_stdout(console), redirect_stderr(console), \
           patch.object(full, "__file__", str(root / "scripts/ct/full.py")), \
           patch.object(full, "load_toml", return_value=manifest), \
           patch.object(full, "host_target", return_value="x86_64-unknown-linux-gnu"), \
           patch.object(full.subprocess, "check_output", return_value="fixture"), \
           patch.object(full, "run_command", side_effect=command), \
           patch.object(full, "run_dudect_cases") as timing, \
           patch.dict(os.environ, GITHUB_STEP_SUMMARY=str(root / "summary.md")), \
           patch.object(sys, "argv", ["full.py"]):
        assert full.main() == 1
        timing.assert_not_called()
      assert f"stopping after failed gate-one step {failed_step}" in console.getvalue()
      assert "artifact build context" in console.getvalue()
      assert "specific preparation error" in console.getvalue()
      report = json.loads((root / "target/ct/x86_64-unknown-linux-gnu/release/ct-report.json").read_text())
      failure, = [step for step in report["steps"] if step["status"] == "fail"]
      assert failure["name"] == failed_step and failure["returncode"] == 17
      assert Path(failure["stderr"]).read_text() == "specific preparation error\n"


def test_target_timing_policy():
  # A target that ct.toml does not time runs no case, so it cannot miss DudeCT evidence.
  ct = {"target": [{"name": "scan-only", "physical_timing": "unsupported"}, {"name": "timed", "physical_timing": "required"}],
        "primitive": [{"id": "every"}, {"id": "some", "physical_timing_unsupported_targets": ["timed"]}]}
  assert not full.physically_timed(ct, "every", "scan-only")
  assert full.physically_timed(ct, "every", "timed") and not full.physically_timed(ct, "some", "timed")
  assert full.physically_timed(ct, "every", "unlisted-host")


def test_confirmation_policy():
  rationale = "fixture"
  assert dudect_confirmation_policy(
    {"dudect_confirmation": {"sample_factor": 4, "review_fraction": 0.75, "rationale": rationale}}
  ) == (4, 0.75)
  for policy in (
    None,
    {"sample_factor": 1, "review_fraction": 0.75, "rationale": rationale},
    {"sample_factor": True, "review_fraction": 0.75, "rationale": rationale},
    {"sample_factor": 4, "review_fraction": 0.0, "rationale": rationale},
    {"sample_factor": 4, "review_fraction": 1.5, "rationale": rationale},
    {"sample_factor": 4, "review_fraction": float("nan"), "rationale": rationale},
    {"sample_factor": 4, "review_fraction": 0.75, "rationale": " "},
  ):
    try:
      dudect_confirmation_policy({} if policy is None else {"dudect_confirmation": policy})
    except ValueError:
      continue
    raise AssertionError(f"invalid confirmation policy accepted: {policy}")


def test_exact_case_selection():
  cases = [{"name": name, "gate": gate} for name, gate in (("alpha", "required"), ("beta", "diagnostic"), ("alphabet", "required"))]
  # Exact names, not substrings; request order; any gate; duplicates collapse.
  assert [case["name"] for case in full.select_dudect_cases_by_name(cases, ["beta", "alpha", "beta"])] == ["beta", "alpha"]
  try:
    full.select_dudect_cases_by_name(cases, ["alph"])
  except ValueError as error:
    assert "unknown DudeCT case(s): alph" in str(error)
  else:
    raise AssertionError("a substring must not select a case")


def test_shard_partition():
  budgets = (10800, 10800, 7200, 3600, 3600, 1800, None, None, None)
  cases = [{"name": f"case{index}", **({} if budget is None else {"timeout_seconds": budget})}
           for index, budget in enumerate(budgets)]
  shards = [[case["name"] for case in full.shard_dudect_cases(cases, (index, 2), 300, "fixture")] for index in (1, 2)]
  # Every case runs in exactly one shard, and the two longest cases run in parallel.
  assert sorted(shards[0] + shards[1]) == sorted(case["name"] for case in cases)
  assert not set(shards[0]) & set(shards[1])
  assert {"case0", "case1"} - set(shards[0]) and {"case0", "case1"} - set(shards[1])
  target = "riscv64gc-unknown-linux-gnu"
  cases = full.required_dudect_cases(full.load_toml(Path(__file__).resolve().parents[2] / "ct.toml"), target)
  shards = [full.shard_dudect_cases(cases, (index, 4), 300, target) for index in range(1, 5)]
  assert sorted(c["name"] for shard in shards for c in shard) == sorted(c["name"] for c in cases)
  # Each signing case took two hours. The 41-minute import must run in parallel with both.
  signing = [shard for shard in shards if any(c["name"].startswith("slhdsa_sha2_128s_sign_") for c in shard)]
  assert len(signing) == 2 and all(len(shard) == 1 for shard in signing)
  # A shard outside 1..N would time nothing and pass.
  for value in ("0/2", "3/2", "2", "a/b"):
    try:
      full.dudect_shard(value)
    except full.argparse.ArgumentTypeError:
      continue
    raise AssertionError(f"invalid shard accepted: {value}")


if __name__ == "__main__":
  test_target_timing_policy()
  test_confirmation_policy()
  test_exact_case_selection()
  test_shard_partition()
  test_utf8_child_process()
  test_windows_shell_entry_paths()
  test_proof_failure_stops_timing()
  test_artifact_failure_reports_child_output()
  main()
