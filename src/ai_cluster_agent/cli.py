"""Project CLI for configuration, reference co-simulation, and DAG scenarios."""
import argparse
import hashlib
import json
import os
import math
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/local.json"


def load_config(path):
    c = json.loads(Path(path).read_text())
    if c.get("schema_version") != 1:
        raise ValueError("unsupported schema_version")
    required = {"ns3_root", "ns3_baseline", "accelsim_root", "gpu_binary", "gpu_library_dir", "cuda_root"}
    if not required.issubset(c["paths"]):
        raise ValueError("missing required paths")
    ids, ports = set(), set()
    if not c["nodes"]:
        raise ValueError("nodes must not be empty")
    for node in c["nodes"]:
        if node["id"] in ids:
            raise ValueError("duplicate node/GPU id")
        ids.add(node["id"])
        for field in ["cpu_cores", "ram_gib"]:
            if not isinstance(node[field], (int, float)) or isinstance(node[field], bool) or node[field] <= 0:
                raise ValueError(f"{field} must be positive")
        for gpu in node["gpus"]:
            if gpu["id"] in ids or gpu["port"] in ports:
                raise ValueError("duplicate GPU id or service port")
            ids.add(gpu["id"])
            ports.add(gpu["port"])
            if isinstance(gpu["port"], bool) or not isinstance(gpu["port"], int) or not 1024 <= gpu["port"] <= 65535:
                raise ValueError("port must be an integer in 1024..65535")
            if gpu["profile"] not in c["gpu_profiles"] or gpu["memory_gib"] <= 0:
                raise ValueError("invalid GPU profile/memory")
    for field in ["link_rate_bps", "link_delay_ns"]:
        if c["network"][field] <= 0:
            raise ValueError(f"{field} must be positive")
    return c


def simulator_env(c):
    env = os.environ.copy()
    paths = [c["paths"]["gpu_library_dir"], str(Path(c["paths"]["cuda_root"]) / "lib64")]
    if env.get("LD_LIBRARY_PATH"):
        paths.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = ":".join(paths)
    return env


def check(c):
    checks = []
    for key, value in c["paths"].items():
        ok = Path(value).exists()
        checks.append({"check": key, "ok": ok, "path": value})
    for key, profile in c["gpu_profiles"].items():
        for field in ["gpu_config", "trace_config"]:
            checks.append({"check": f"{key}.{field}", "ok": Path(profile[field]).is_file(), "path": profile[field]})
    checks.append({"check": "legacy_csv", "ok": Path(c["workload"]["legacy_csv"]).is_file()})
    lib = Path(c["paths"]["gpu_library_dir"]) / "libcudart.so"
    checks.append({"check": "simulator_cuda_library", "ok": lib.is_file(), "path": str(lib)})
    binary = Path(c["paths"]["gpu_binary"])
    if binary.is_file() and shutil.which("ldd"):
        result = subprocess.run(["ldd", str(binary)], env=simulator_env(c), capture_output=True, text=True, timeout=20)
        correct_lib = any("libcudart.so => " + str(lib) in line for line in result.stdout.splitlines())
        checks.append({"check": "dynamic_libraries", "ok": result.returncode == 0 and "not found" not in result.stdout and correct_lib, "details": result.stdout.strip()})
    else:
        checks.append({"check": "dynamic_libraries", "ok": False, "details": "binary or ldd missing"})
    return {"environment_ok": all(x["ok"] for x in checks), "cosim_ready": False, "agent_ready": False,
            "reference_test_available": (ROOT / "runs/bin/causal-reference").is_file(),
            "dag_runtime_available": (ROOT / "runs/bin/dag-runtime").is_file(),
            "note": "Environment checks do not validate synchronization or GPU profiles.", "checks": checks}


def gpu_command(c, gpu_id, workdir):
    matches = [g for n in c["nodes"] for g in n["gpus"] if g["id"] == gpu_id]
    if len(matches) != 1:
        raise ValueError("unknown GPU id")
    gpu = matches[0]
    profile = c["gpu_profiles"][gpu["profile"]]
    return [c["paths"]["gpu_binary"], "--host", "127.0.0.1", "--port", str(gpu["port"]),
            "--reset-mode", "none", "--empty-trace", str(workdir / "empty-kernelslist.g"),
            "-config", profile["gpu_config"], "-config", profile["trace_config"]]


def launch_gpu(c, gpu_id):
    report = check(c)
    if not report["environment_ok"]:
        raise ValueError("environment check failed; run doctor")
    # Independent daemon only; this is explicitly not a synchronized simulation.
    run = ROOT / "runs" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + gpu_id)
    command = gpu_command(c, gpu_id, run)
    run.mkdir(parents=True)
    gpu = next(g for n in c["nodes"] for g in n["gpus"] if g["id"] == gpu_id)
    profile_dir = Path(c["gpu_profiles"][gpu["profile"]]["gpu_config"]).parent
    for source in profile_dir.iterdir():
        if source.is_file():
            shutil.copy2(source, run / source.name)
    (run / "empty-kernelslist.g").touch()
    (run / "manifest.json").write_text(json.dumps({"config": c, "command": command, "status": "standalone_daemon"}, indent=2))
    print("Starting standalone GPU daemon; reference test provides NS-3 coupling. Ctrl-C to stop.", flush=True)
    print("Run directory:", run, flush=True)
    return subprocess.call(command, cwd=run, env=simulator_env(c))


def snapshot(c):
    target = ROOT / "baselines" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    target.mkdir(parents=True)
    entries = []
    repos = {"ns3": Path(c["paths"]["ns3_root"]), "accelsim": Path(c["paths"]["accelsim_root"]).parent}
    for label, repo in repos.items():
        dest = target / label
        dest.mkdir()
        def git(*args):
            return subprocess.check_output(["git", "-C", str(repo), *args])
        head = git("rev-parse", "HEAD").decode().strip()
        (dest / "working-tree.patch").write_bytes(git("diff", "--binary", "HEAD"))
        (dest / "status.txt").write_bytes(git("status", "--short"))
        tracked = git("diff", "--name-only", "-z", "HEAD").decode().split("\0")
        untracked = git("ls-files", "--others", "--exclude-standard", "-z").decode().split("\0")
        # Preserve modified tracked files and relevant new source; exclude huge logs/traces/binaries.
        selected = set(p for p in tracked if p)
        selected.update(p for p in untracked if p and Path(p).suffix in {".cc", ".h", ".cpp", ".hpp", ".py", ".sh", ".cu"}
                        and (p.startswith("gpu-simulator/") or p.startswith("my-app/") or "/" not in p))
        if label == "ns3":
            selected.update(["scratch/second-alone-run.cc", "scratch/tasks.csv"])
        records = []
        for relative in sorted(selected):
            source = repo / relative
            if not source.is_file():
                continue
            output = dest / "files" / relative
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, output)
            records.append({"path": relative, "sha256": hashlib.sha256(source.read_bytes()).hexdigest()})
        entries.append({"name": label, "root": str(repo), "head": head, "files": records})
    manifest = {"scope": "source/config baseline only; no logs, binaries, or full trace archive", "repositories": entries}
    (target / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ["validate", "doctor", "snapshot", "status"]:
        sub.add_parser(name)
    gpu = sub.add_parser("gpu-daemon", help="launch standalone unvalidated GPU service")
    gpu.add_argument("--gpu", default="gpu-0")
    for name in ["validate-scenario", "run"]:
        runtime_parser = sub.add_parser(name)
        runtime_parser.add_argument("--scenario", default=str(ROOT / "configs/runtime-demo.json"))
        if name == "run": runtime_parser.add_argument("--wall-timeout", type=float, default=900)
    args = parser.parse_args()
    try:
        if args.command == "validate-scenario":
            from .scenario import normalize
            _, effective = normalize(args.scenario, args.config)
            print(json.dumps({"valid": True, "jobs": len(effective["jobs"]), "stages": sum(len(j["stages"]) for j in effective["jobs"]), "used_gpus": effective["used_gpus"]}, indent=2))
            return 0
        if args.command == "run":
            from .runner import run_scenario
            if not math.isfinite(args.wall_timeout) or args.wall_timeout <= 0: raise ValueError("wall timeout must be positive")
            report = run_scenario(args.scenario, args.wall_timeout, args.config)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0 if report["passed"] else 1
        c = load_config(args.config or DEFAULT_CONFIG)
        if args.command == "validate":
            print("Configuration structure valid. Simulator/Agent implementation is not validated.")
        elif args.command == "doctor":
            report = check(c)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0 if report["environment_ok"] else 1
        elif args.command == "snapshot":
            snapshot(c)
        elif args.command == "status":
            print((ROOT / "docs/STATUS.md").read_text())
        elif args.command == "gpu-daemon":
            return launch_gpu(c, args.gpu)
    except KeyboardInterrupt:
        return 130
    except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
