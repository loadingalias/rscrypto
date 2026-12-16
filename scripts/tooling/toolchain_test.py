"""Check provisioning and native execution command generation for every host."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
  catalog = tomllib.loads((ROOT / ".config/tooling.toml").read_text())
  hosts = {row["rust-host"]: row["components"] for row in catalog.values() if isinstance(row, dict) and "rust-host" in row}
  hosts["aarch64-apple-darwin"] = tomllib.loads((ROOT / "rust-toolchain.toml").read_text())["toolchain"]["components"]
  # rust-toolchain.toml owns the one compiler for every host and lane.
  channel = tomllib.loads((ROOT / "rust-toolchain.toml").read_text())["toolchain"]["channel"]
  with tempfile.TemporaryDirectory() as temporary:
    root = Path(temporary)
    for name in (
      "scripts/lib/toolchain.py",
      "scripts/lib/toolchain.sh",
      "scripts/lib/python.sh",
      "scripts/lib/rail-plan.sh",
      "scripts/test/test.sh",
      "scripts/test/test-examples.sh",
      "rust-toolchain.toml",
      "Cargo.toml",
    ):
      path = root / name
      path.parent.mkdir(parents=True, exist_ok=True)
      shutil.copy2(ROOT / name, path)
    binary = root / "bin"
    binary.mkdir()
    stub = binary / "stub"
    stub.write_text(
      f"#!{sys.executable}\n"
      + """
import json, os, sys
from pathlib import Path
name = Path(sys.argv[0]).name
if name == 'rustc':
  print('host: ' + os.environ['FIXTURE_HOST'])
else:
  with open(os.environ['COMMAND_LOG'], 'a') as log:
    log.write(json.dumps({'command': [name, *sys.argv[1:]], 'channel': os.environ.get('RUSTUP_TOOLCHAIN')}) + '\\n')
  if name == 'cargo' and sys.argv[1] == 'metadata':
    print(json.dumps({'packages': [{'name': 'rscrypto', 'targets': [
      {'name': 'aead_seal_open', 'kind': ['example'], 'crate_types': ['bin'],
       'required-features': ['alloc', 'xchacha20poly1305', 'os-entropy']}]}]}))
"""
    )
    stub.chmod(0o755)
    for name in ("rustc", "cargo", "cargo-nextest", "rustup"):
      (binary / name).symlink_to(stub)
    log = root / "commands.jsonl"
    env = {key: value for key, value in os.environ.items() if key not in ("BASH_ENV", "ENV") and not key.startswith("BASH_FUNC_")}
    env.update(PATH=str(binary) + os.pathsep + os.environ["PATH"], PYTHON=sys.executable, COMMAND_LOG=str(log), RUSTUP_TOOLCHAIN="wrong-ambient-channel")

    def run(command, host):
      log.write_text("")
      result = subprocess.run(command, check=False, cwd=root, env={**env, "FIXTURE_HOST": host}, text=True, capture_output=True, timeout=20)
      assert result.returncode == 0, result.stderr
      return [json.loads(line) for line in log.read_text().splitlines()]

    for host in sorted(hosts):
      for requested in ([], hosts[host]):
        components = [arg for component in requested for arg in ("--component", component)]
        commands = run([sys.executable, "scripts/lib/toolchain.py", "--install", *components], host)
        assert [row["command"] for row in commands] == [
          [
            "rustup",
            "toolchain",
            "install",
            channel,
            "--profile",
            "minimal",
            *[arg for component in dict.fromkeys(["clippy", "rustfmt", *requested]) for arg in ("--component", component)],
          ]
        ], (host, requested, commands)
      commands = run(["bash", "scripts/test/test.sh", "--all", "--portable", "--lib", "two words"], host)
      assert commands and all(row["channel"] == channel for row in commands), (host, commands)
      assert commands[-1]["command"][-1] == "two words"
      commands = run([sys.executable, "scripts/lib/toolchain.py", "--exec", "cargo", "build", "two words"], host)
      assert commands == [{"command": ["cargo", "build", "two words"], "channel": channel}]
      for arguments in (
        ["rustc", "--release", "--", "--emit=obj,link", "--print", "link-args"],
        ["clippy", "--", "-D", "warnings"],
        ["run", "--", "--msrv", "--exec", "two words", ""],
      ):
        commands = run(["bash", "scripts/lib/toolchain.sh", "--exec", "cargo", *arguments], host)
        assert commands == [{"command": ["cargo", *arguments], "channel": channel}], commands
      commands = run(["bash", "scripts/test/test-examples.sh"], host)
      assert len(commands) == 2 and all(row["channel"] == channel for row in commands), (host, commands)
      assert commands[-1]["command"] == [
        "cargo",
        "run",
        "--locked",
        "--quiet",
        "--no-default-features",
        "--example",
        "aead_seal_open",
        "--features",
        "alloc,xchacha20poly1305,os-entropy",
      ]
    # There is no per-target selector: the canonical channel is the only answer.
    result = subprocess.check_output([sys.executable, str(ROOT / "scripts/lib/toolchain.py")], text=True).strip()
    assert result == channel, result
    for arguments in (["--exec"], ["--msrv", "--exec", "cargo", "build"]):
      rejected = subprocess.run([sys.executable, "scripts/lib/toolchain.py", *arguments], check=False, cwd=root, env=env, text=True, capture_output=True, timeout=20)
      assert rejected.returncode == 2, (arguments, rejected.stderr)
    assert not (ROOT / ".config/toolchains.toml").exists(), "a second toolchain contract reappeared"
  print(f"Toolchain provisioning and execution regressions passed for {len(hosts)} hosts")


if __name__ == "__main__":
  main()
