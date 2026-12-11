#!/usr/bin/env -S uv run python
"""Bound a whole benchmark/profile process tree, reserving time for shutdown."""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
import signal
import subprocess
import sys

# Embedded Windows Python omits the script directory from its import path.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from settings import MAX_RUN_SECONDS, load


_child: subprocess.Popen | None = None
_received: list[int] = []


def forward(signum, _frame):
  """Pass a termination request to the measured process group.

  A handler that raises can interrupt Popen.wait between taking and releasing its lock; the next wait
  then blocks forever, and on Darwin no signal interrupts it. So the handler never raises.
  """
  _received.append(signum)
  if _child is not None:
    with contextlib.suppress(OSError, subprocess.SubprocessError):
      stop(_child, signum)


def stop(process: subprocess.Popen, sig: int) -> None:
  try:
    if os.name == "posix":
      os.killpg(process.pid, sig)
    elif process.poll() is None:
      subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], check=False,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
  except ProcessLookupError:
    pass
  except PermissionError:
    # Darwin can return EPERM for a group containing only zombies. Do not turn
    # successful shutdown into a permission failure, or hide a live denied process.
    if sys.platform != "darwin":
      raise
    members = subprocess.check_output(["ps", "-axo", "pgid=,stat="], text=True)
    if any(int(group) == process.pid and not state.startswith("Z")
           for group, state in (line.split() for line in members.splitlines())):
      raise


def run(command: list[str], seconds: float, *, maximum: int = MAX_RUN_SECONDS) -> int:
  global _child
  if not 0 < seconds <= maximum <= load()["max_comparison_seconds"]:
    raise ValueError(f"run budget must be positive and at most {maximum} seconds")
  grace = min(5.0, seconds / 10)
  with subprocess.Popen(command, start_new_session=os.name == "posix") as process:
    _child = process
    if _received:
      stop(process, _received[0])
    try:
      status = process.wait(timeout=seconds - grace)
      if not _received:
        return status
    except subprocess.TimeoutExpired:
      print(f"error: {seconds:g}s run budget exhausted; stopping the process tree", file=sys.stderr, flush=True)
      stop(process, signal.SIGTERM)
    try:
      process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
      pass
    finally:
      _child = None
      stop(process, signal.SIGKILL if os.name == "posix" else signal.SIGTERM)
    process.wait()
    return 128 + _received[0] if _received else 124


def main(arguments: list[str]) -> int:
  if arguments[:1] == ["--bench"]:
    import runner
    args = runner.parse(["bench", *arguments[1:]])
    catalog = runner.load_catalog()
    command = [sys.executable, str(Path(runner.__file__)), "bench", *arguments[1:]]
    # Build and measure each target with the same feature/internal flags before
    # moving to the next target. Combining targets can change those flags and
    # rebuild everything inside the measurement deadline.
    build = load()["max_comparison_seconds"]
    targets = dict.fromkeys(row["bench"] for row in runner.requests(args, catalog))
    if args.list and not args.list_target:
      for bench in targets:
        status = run([*command, "--list-target", bench], build, maximum=build)
        if status:
          return status
      return 0
    if not (args.list or args.list_target or args.prepare_archive or args.run_archive):
      runs = runner.measurement_runs(args, catalog)
      built = set()
      for index, selectors in enumerate(runs, 1):
        options = [value for name in selectors for value in ("--run-selector", name)]
        selected = runner.parse(["bench", *arguments[1:], *options])
        bench = runner.requests(selected, catalog)[0]["bench"]
        if bench not in built:
          status = run([*command, *options, "--list", "--list-target", bench], build, maximum=build)
          if status:
            return status
          built.add(bench)
        label = selectors[0] if len(selectors) == 1 else bench
        budget = runner.run_budget(selected, catalog)
        print(f"Measurement {index}/{len(runs)}: {', '.join(selectors)} ({budget}s budget)", flush=True)
        status = run([*command, *options, *(["--run-label", label] if len(runs) > 1 else [])],
                     budget, maximum=build)
        if status:
          return status
      return 0
    if args.prepare_archive:
      # Preparation builds every selected target and measures nothing, so it gets the build bound.
      return run(command, build, maximum=build)
    return run(command, runner.run_budget(args, catalog), maximum=build)
  return run(arguments, load()["max_run_seconds"])


if __name__ == "__main__":
  signal.signal(signal.SIGTERM, forward)
  signal.signal(signal.SIGINT, forward)
  try:
    raise SystemExit(main(sys.argv[1:]))
  except (ValueError, OSError) as error:
    print(f"error: {error}", file=sys.stderr)
    raise SystemExit(2)
