"""Check provider features, its own normal/build dependency graph, and the rustls pins of the tools and fuzz."""

import argparse
import json
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/lib"))
import toolchain

PACKAGE = "rscrypto-rustls"
# The keys that choose a dependency's source and version; features may differ per tool.
PIN_KEYS = ("version", "git", "rev", "branch", "tag", "path", "registry")


def runtime_matrix():
  return [
    ("tls-x25519-p256-aes", ["os-entropy", "hkdf", "aes-gcm", "x25519", "ecdsa-p256"]),
    ("tls-p256-rsa-aes", ["os-entropy", "hkdf", "aes-gcm", "p256-ecdh", "rsa"]),
    ("tls-p384-p384-aes", ["os-entropy", "hkdf", "aes-gcm", "p384-ecdh", "ecdsa-p384"]),
    ("tls-x25519-ed25519-chacha", ["os-entropy", "hkdf", "chacha20poly1305", "x25519", "ed25519"]),
    ("tls-hybrid-p256-aes", ["os-entropy", "hkdf", "aes-gcm", "x25519", "ml-kem", "ecdsa-p256"]),
    ("tls-hybrid-ed25519-chacha", ["os-entropy", "hkdf", "chacha20poly1305", "x25519", "ml-kem", "ed25519"]),
    ("tls-hybrid-mldsa-aes", ["os-entropy", "hkdf", "aes-gcm", "x25519", "ml-kem", "ml-dsa"]),
    ("tls-x25519-mldsa-chacha", ["os-entropy", "hkdf", "chacha20poly1305", "x25519", "ml-dsa"]),
    # The CNSA 2.0 profile alone, without a curve, RSA, or a composite.
    ("tls-cnsa2-aes", ["os-entropy", "hkdf", "aes-gcm", "ml-kem", "ml-dsa"]),
    # Composite ML-DSA alone, without stand-alone ML-DSA or a traditional signature feature.
    ("tls-hybrid-composite-aes", ["os-entropy", "hkdf", "aes-gcm", "x25519", "ml-kem", "mldsa65-ed25519", "mldsa65-ecdsa-p256"]),
    # A client that supplies its own entropy, so no os-entropy.
    ("tls-caller-entropy", ["sha2", "hmac", "hkdf", "aes-gcm", "chacha20poly1305", "x25519", "ml-kem", "p256-ecdh", "p384-ecdh", "ecdsa-p256", "ecdsa-p384", "ed25519", "rsa"]),
    # Transport-neutral QUIC endpoint keys alone: no TLS bundle or os-entropy.
    ("quic-endpoint", ["aes-gcm", "hkdf"]),
    ("ech-scoped-entropy", ["ech", "chacha20-rng"]),
  ]


def runtime_suites(name, features):
  # Require each suite separately. QUIC can pass when Cargo excludes every TLS test.
  if name == "tls-hybrid-composite-aes":
    yield "=tests::tls::handshakes_authenticate_with_each_composite"
  elif name == "ech-scoped-entropy":
    yield "tests::hpke::"
  elif name != "quic-endpoint":
    yield "tests::profiles::"
    if name == "tls-caller-entropy":
      yield "tests::tls12::"
    elif name == "tls-cnsa2-aes":
      yield "tests::profiles::cnsa2_"
  if name == "quic-endpoint" or {"aes-gcm", "hkdf"}.issubset(features):
    yield "quic::"


def feature_matrix(root=ROOT, *, target=None):
  core = tomllib.loads((root / "Cargo.toml").read_text())
  provider = tomllib.loads((root / PACKAGE / "Cargo.toml").read_text())
  if provider["package"]["rust-version"] != core["package"]["rust-version"]:
    raise ValueError("the provider rust-version must match rscrypto")
  graph = provider["features"]
  for feature, edges in graph.items():
    if feature == "default":
      continue
    primitives = ["hpke", "x25519", "aes-gcm"] if feature == "ech" else [feature]
    expected = ["rscrypto/" + name for name in primitives]
    if edges != expected or any(name not in core["features"] for name in primitives):
      raise ValueError(f"provider feature {feature} must enable {expected}")
  excluded = {"default", "os-entropy"} if target == "wasm32-unknown-unknown" else set()
  available = set(graph) - excluded
  rows = [
    ("empty", []),
    ("default", ["default"]),
    ("native", sorted(available - {"default", "portable-only"})),
    ("all", sorted(available)),
    *[("kx-" + feature, ["os-entropy", feature]) for feature in ("x25519", "p256-ecdh", "p384-ecdh")],
    ("kx-hybrid", ["os-entropy", "x25519", "ml-kem"]),
    # Each NIST-curve hybrid and pure ML-KEM alone.
    ("kx-p256-hybrid", ["os-entropy", "p256-ecdh", "ml-kem"]),
    ("kx-p384-hybrid", ["os-entropy", "p384-ecdh", "ml-kem"]),
    ("kx-mlkem", ["os-entropy", "ml-kem"]),
    *[("sign-" + feature, ["os-entropy", feature]) for feature in ("ecdsa-p256", "ecdsa-p384", "ed25519", "rsa", "ml-dsa", "mldsa65-ed25519", "mldsa65-ecdsa-p256")],
    *runtime_matrix(),
    *[(feature, [feature]) for feature in sorted(set(graph) - {"default"})],
  ]
  return [(name, features) for name, features in rows if excluded.isdisjoint(features)]


def rustls_pins(manifest):
  """Map each `rustls` or `rustls-*` crate that `manifest` names to its pin keys."""
  data = tomllib.loads(manifest.read_text())
  pins = {}
  for table in (data, data.get("workspace", {}), *data.get("target", {}).values()):
    for kind in ("dependencies", "dev-dependencies", "build-dependencies"):
      for key, dependency in table.get(kind, {}).items():
        if isinstance(dependency, str):
          dependency = {"version": dependency}
        name = dependency.get("package", key)
        # A `workspace = true` dependency takes the pin of its workspace manifest.
        if (name == "rustls" or name.startswith("rustls-")) and not dependency.get("workspace"):
          pins[name] = {field: dependency[field] for field in PIN_KEYS if field in dependency}
  return pins


def check_tool_pins(root=ROOT):
  """Require the tools and fuzz workspaces to pin rustls crates exactly as the provider does.

  Each workspace has its own lockfile, so Cargo cannot share the provider's pin with it.
  """
  provider = rustls_pins(root / PACKAGE / "Cargo.toml")
  for manifest in [root / "tools/Cargo.toml", *sorted((root / "tools").glob("*/Cargo.toml")), root / "fuzz/Cargo.toml"]:
    path = manifest.relative_to(root)
    for name, pin in rustls_pins(manifest).items():
      if name not in provider:
        raise ValueError(f"{path} pins {name}, which {PACKAGE} does not pin")
      if pin != provider[name]:
        raise ValueError(f"{path} pins {name} as {pin}; {PACKAGE} pins it as {provider[name]}")


def feature_args(features):
  return ["--no-default-features", *(["--features", ",".join(features)] if features else [])]


def supports_std(target):
  return "-none" not in target


def run(command, root=ROOT):
  print("+ " + " ".join(command), flush=True)
  subprocess.run(command, cwd=root, check=True)


def no_c(features, root=ROOT):
  command = [
    "cargo",
    "+" + toolchain.channel(),
    "tree",
    "--locked",
    "-p",
    PACKAGE,
    "-e",
    "normal,build",
    "--target",
    "all",
    "--prefix",
    "none",
    "--format",
    "{p}",
    *feature_args(features),
  ]
  print("+ " + " ".join(command), flush=True)
  tree = subprocess.check_output(command, cwd=root, text=True)
  packages = {line.split()[0] for line in tree.splitlines() if line.strip()}
  if PACKAGE not in packages:
    raise ValueError("Cargo returned no provider dependency graph")
  forbidden = {name for name in packages if name in {"ring", "openssl-sys", "boring-sys", "cc", "cmake"} or name.startswith("aws-lc-")}
  if forbidden:
    raise ValueError("provider normal/build graph contains forbidden packages: " + ", ".join(sorted(forbidden)))
  # Operating-system entropy comes from rscrypto itself, so no entropy crate enters any graph.
  if "getrandom" in packages:
    raise ValueError("provider normal/build graph links getrandom through: " + ", ".join(sorted(getrandom_dependents(features, root))))


def getrandom_dependents(features, root=ROOT):
  """Packages that depend directly on any getrandom version in the provider graph."""
  command = [
    "cargo",
    "+" + toolchain.channel(),
    "tree",
    "--locked",
    "-p",
    PACKAGE,
    "-e",
    "normal,build",
    "--target",
    "all",
    "--prefix",
    "depth",
    "--format",
    "{p}",
    *feature_args(features),
  ]
  tree = subprocess.check_output(command, cwd=root, text=True)
  dependents = set()
  parents = []
  for line in tree.splitlines():
    stripped = line.lstrip("0123456789")
    if not stripped.strip():
      continue
    depth = int(line[: len(line) - len(stripped)])
    name = stripped.split()[0]
    del parents[depth:]
    if name == "getrandom" and parents:
      dependents.add(parents[-1])
    parents.append(name)
  return dependents


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("mode", choices=("lint", "build", "features", "runtime", "no-c"))
  parser.add_argument("--target")
  parser.add_argument("--fix", action="store_true")
  parser.add_argument("--all-targets", action="store_true")
  parser.add_argument("--list", action="store_true")
  args = parser.parse_args()
  matrix = feature_matrix(target=args.target if args.mode != "no-c" else None)
  check_tool_pins()
  if args.list:
    print(json.dumps(matrix, indent=2))
    return
  if args.mode == "no-c":
    # Cargo dependency features are additive. The all row is a superset of
    # every combination, including combinations beyond the compile matrix.
    for name, features in matrix:
      print("Provider no-C graph: " + name, flush=True)
      no_c(features)
    return
  target = args.target or toolchain.host()
  if not supports_std(target):
    parser.error("the provider requires a std target")
  if args.mode == "runtime":
    if target != toolchain.host():
      parser.error("runtime feature checks require execution on the native host")
    for name, features in runtime_matrix():
      for portable in (False, True):
        print(f"Provider runtime: {name} / portable={portable}", flush=True)
        selected = [*features, *(["portable-only"] if portable else [])]
        command = ["cargo", "+" + toolchain.channel(), "nextest", "run", "--locked", "-p", PACKAGE, "--lib", "--release", *feature_args(selected)]
        for suite in runtime_suites(name, features):
          run([*command, "--no-tests", "fail", "-E", f"test({suite})", "--success-output", "final"])
    return
  if args.mode in ("lint", "build"):
    for name, features in matrix:
      if name not in ("native", "all"):
        continue
      run(
        [
          "cargo",
          "+" + toolchain.channel(),
          "clippy" if args.mode == "lint" else "build",
          "--locked",
          "-p",
          PACKAGE,
          "--target",
          target,
          "--all-targets" if args.all_targets else "--lib",
          *(["--release"] if name == "native" else []),
          *feature_args(features),
          *(["--fix", "--allow-dirty", "--allow-staged"] if args.fix else []),
        ]
      )
    return
  for channel in dict.fromkeys([toolchain.channel(), toolchain.msrv()]):
    for name, features in matrix:
      print(f"Provider features: {channel} / {target} / {name}", flush=True)
      run(["cargo", "+" + channel, "check", "--locked", "-p", PACKAGE, "--lib", "--target", target, *feature_args(features)])


if __name__ == "__main__":
  main()
