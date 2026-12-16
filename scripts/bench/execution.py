"""Shared Cargo builds, Criterion discovery, and execution evidence."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile
import tomllib
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from evidence import collect
from evidence_bundle import digest
from toolchain import select


def read_json(path: Path):
  return json.loads(path.read_text())


def write_json(path: Path, value) -> None:
  path.write_text(json.dumps(value, indent=2) + "\n")


def identity(value) -> str:
  return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def exit_code(error) -> int:
  if isinstance(error, subprocess.CalledProcessError):
    return error.returncode if error.returncode > 0 else 128 - error.returncode
  if isinstance(error, SystemExit):
    return int(error.code or 0)
  return 130 if isinstance(error, KeyboardInterrupt) else 1


def execute(command: list[str], output: Path, *, env=None, capture=False) -> str:
  print(f"Running: {shlex.join(command)}", flush=True)
  with output.open("a+") as log:
    log.write(f"\nRunning: {shlex.join(command)}\n")
    log.flush()
    if capture:
      result = subprocess.run(command, env=env, capture_output=True, check=False)
      stdout = result.stdout.decode("utf-8", errors="replace")
      stderr = result.stderr.decode("utf-8", errors="replace")
      log.write(stdout)
      log.write(stderr)
      if result.returncode:
        sys.stderr.write(stdout)
        sys.stderr.write(stderr)
        sys.stderr.flush()
        raise subprocess.CalledProcessError(result.returncode, command)
      return stdout
    with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
      assert process.stdout is not None
      for raw_line in process.stdout:
        line = raw_line.decode("utf-8", errors="replace")
        log.write(line)
        print(line, end="", flush=True)
      status = process.wait()
    if status:
      raise subprocess.CalledProcessError(status, command)
  return ""


def build_environment() -> None:
  select()
  local = os.environ.get("RSCRYPTO_BENCH_MODE", "remote" if os.environ.get("DEV_MACHINE_TARGET") else "local") == "local"
  if local and platform.system() == "Darwin" and not {"RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS"} & os.environ.keys():
    os.environ["RUSTFLAGS"] = "-C target-cpu=native"


def build_command(binary: str, features: list[str], manifest: str | None = None) -> list[str]:
  return [
    "cargo",
    "bench",
    "--locked",
    "--profile",
    "bench",
    "--features",
    ",".join(sorted(set(features))),
    "--no-default-features",
    "--bench",
    binary,
    *(["--manifest-path", manifest] if manifest else []),
  ]


def hardware() -> dict:
  host = {"system": platform.system(), "machine": platform.machine(), "cpus": os.cpu_count()}
  if platform.system() == "Darwin":
    host["model"] = subprocess.check_output(["sysctl", "-n", "hw.model", "machdep.cpu.brand_string"], text=True).strip()
  elif Path("/proc/cpuinfo").is_file():
    fields = {
      "vendor_id",
      "model name",
      "cpu family",
      "model",
      "stepping",
      "siblings",
      "cpu cores",
      "Features",
      "flags",
      "CPU architecture",
      "CPU implementer",
      "CPU part",
      "machine",
      "processor",
      "cpu",
      "revision",
      "platform",
    }
    host["cpu"] = sorted({line.strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if ":" in line and line.split(":", 1)[0].strip() in fields})
  else:
    host["model"] = platform.processor()
  return host


def build_identity() -> dict:
  root = Path.cwd()
  paths = [directory / ".cargo" / name for directory in (root, *root.parents) for name in ("config", "config.toml")]
  cargo_home = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo"))
  paths += [cargo_home / name for name in ("config", "config.toml")]
  # File contents, rather than checkout paths, identify configuration. Missing
  # files are omitted; the manifest's source revision is the A/B variable.
  configs = [digest(path) for path in dict.fromkeys(paths) if path.is_file()]
  return {
    "environment": collect(),
    "rustc": subprocess.check_output([os.environ.get("RUSTC", "rustc"), "-Vv"], text=True).strip(),
    "cargo": subprocess.check_output(["cargo", "-V"], text=True).strip(),
    "profiles": tomllib.loads((root / "Cargo.toml").read_text()).get("profile", {}),
    "benchmark_workspace_profiles": {"tools/Cargo.toml": tomllib.loads((root / "tools/Cargo.toml").read_text())["profile"]},
    "cargo_config_sha256": configs,
    "host": hardware(),
  }


def flagged(env: dict, rustflags: list[str]) -> dict:
  """Append one configuration's code-generation flags to the inherited flags, at Cargo's highest precedence.

  Cargo reads CARGO_ENCODED_RUSTFLAGS before RUSTFLAGS, and either one replaces configuration-file flags.
  """
  env = dict(env)
  encoded = env.pop("CARGO_ENCODED_RUSTFLAGS", "")
  inherited = env.pop("RUSTFLAGS", "")
  base = encoded.split("\x1f") if encoded else inherited.split()
  env["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join([*base, *rustflags])
  return env


def build(command: list[str], log: Path, env: dict, rustflags: list[str] | None = None) -> dict:
  binary = command[command.index("--bench") + 1]
  if rustflags:
    env = flagged(env, rustflags)
  messages = execute([*command, "--no-run", "--message-format=json"], log, env=env, capture=True)
  artifacts = [
    message
    for line in messages.splitlines()
    if (message := json.loads(line)).get("reason") == "compiler-artifact"
    and message.get("executable")
    and message["target"]["name"] == binary
    and "bench" in message["target"]["kind"]
  ]
  if len(artifacts) != 1:
    raise ValueError(f"expected one Cargo executable for {binary}, got {len(artifacts)}")
  path = Path(artifacts[0]["executable"]).resolve()
  if not path.is_file() or not os.access(path, os.X_OK):
    raise ValueError(f"missing benchmark executable: {path}")
  return {"path": str(path), "sha256": digest(path), "cargo": artifacts[0], "command": command, **({"rustflags": list(rustflags)} if rustflags else {})}


def unchanged(artifact: dict) -> None:
  if digest(Path(artifact["path"])) != artifact["sha256"]:
    raise ValueError(f"benchmark executable changed: {artifact['path']}")


def discover(artifact: dict, pattern: str, log: Path, env: dict) -> list[str]:
  unchanged(artifact)
  command = [artifact["path"], "--bench", "--list", "--format", "terse"]
  if pattern:
    command += ["--", pattern]
  listing = execute(command, log, env=env, capture=True)
  cases = [line.removesuffix(": benchmark") for line in listing.splitlines() if line.endswith(": benchmark")]
  if len(cases) != len(set(cases)):
    raise ValueError("ambiguous duplicate case identities")
  # Criterion lists an id longer than 100 bytes as its first 100 bytes and "...", which no filter matches.
  if truncated := [case for case in cases if len(case.encode()) > 100]:
    raise ValueError(f"Criterion truncated a benchmark id over 100 bytes: {truncated[0]}")
  unchanged(artifact)
  return cases


def match_cases(artifact, cases, patterns, log, env):
  unchanged(artifact)
  with tempfile.TemporaryDirectory(prefix="rscrypto-filters-") as directory:
    request = Path(directory) / "request.json"
    write_json(request, {"cases": cases, "patterns": list(dict.fromkeys(patterns))})
    output = execute([artifact["path"], "--rscrypto-filter-cases", str(request)], log, env=env, capture=True)
  unchanged(artifact)
  return json.loads(output)


def source_evidence(root: Path) -> None:
  names = subprocess.check_output(
    [
      "git",
      "ls-files",
      "--cached",
      "--others",
      "--exclude-standard",
      "-z",
      "--",
      "Cargo.toml",
      "Cargo.lock",
      "build.rs",
      "rust-toolchain.toml",
      ".cargo",
      ".config",
      "src",
      "benches",
      "scripts",
      "rscrypto-rustls",
      "tools/Cargo.toml",
      "tools/Cargo.lock",
      "tools/provider-bench",
    ]
  )
  write_json(root / "source.json", {name: digest(Path(name)) if Path(name).is_file() else None for name in sorted(set(names.decode().split("\0")) - {""})})
  write_json(
    root / "source-state.json",
    {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(), "status": subprocess.check_output(["git", "status", "--short"], text=True)},
  )


def evidence_directory(output: Path | None, name: str) -> Path:
  root = Path(__file__).resolve().parents[2]
  directory = (output or root / "benchmark_results" / f"{name}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}").resolve()
  directory.mkdir(parents=True, exist_ok=False)
  os.chdir(root)
  build_environment()
  source_evidence(directory)
  return directory


def write_checksums(output: Path) -> None:
  paths = sorted(path for path in output.rglob("*") if path.is_file() and path.name != "SHA256SUMS")
  (output / "SHA256SUMS").write_text("".join(f"{digest(path)}  {path.relative_to(output)}\n" for path in paths))


def run_provider(output: Path, name: str, args: list[str], *, features: str = "ml-dsa") -> None:
  manifest = str(Path.cwd() / "tools/provider-bench/Cargo.toml")
  command = ["cargo", "build", "--locked", "--release", "--manifest-path", manifest, "--features", features, "--bin", name]
  with (output / "build.log").open("wb") as log:
    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=600)
  metadata = json.loads(subprocess.check_output(["cargo", "metadata", "--locked", "--no-deps", "--format-version=1", "--manifest-path", manifest]))
  binary = Path(metadata["target_directory"]) / "release" / (name + (".exe" if os.name == "nt" else ""))
  run = [str(binary), *args]
  write_json(output / "provenance.json", {"build": command, "run": run, "identity": build_identity(), "executable_sha256": digest(binary)})
  shutil.copyfile(binary, output / binary.name)
  resources = name == "resources"
  with (output / f"{name}.json").open("wb") as result, (output / "stderr.log").open("wb") as errors:
    completed = subprocess.run(run, stdout=result, stderr=errors, timeout=120 if resources else 605, check=not resources)
  if resources:
    (output / "exit-code.txt").write_text(f"{completed.returncode}\n")
  write_checksums(output)
  completed.check_returncode()
