"""Multi-session Google Colab parallel runner wrapping the `colab` CLI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile
from typing import Sequence

COLAB_BIN = str(Path.home() / ".local" / "bin" / "colab")
PROVISION_TIMEOUT_S = 180
_REPO_ROOT = Path(__file__).resolve().parents[1]
_BUNDLE_ITEMS = (
    "src",
    "scripts",
    "configs",
    "assets",
    "pyproject.toml",
    "uv.lock",
    "README.md",
    "LICENSE",
)


def _tar_filter(tarinfo: tarfile.TarInfo) -> tarfile.TarInfo | None:
    parts = Path(tarinfo.name).parts
    if "__pycache__" in parts or tarinfo.name.endswith((".pyc", ".pyo", ".DS_Store")):
        return None
    return tarinfo


def build_source_bundle(repo_root: Path | str, out_tar_path: Path | str) -> Path:
    """Create a clean .tar.gz bundle of the repo code/configs/assets without __pycache__/.pyc."""
    root = Path(repo_root).resolve()
    out_path = Path(out_tar_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_path, "w:gz") as tf:
        for rel in _BUNDLE_ITEMS:
            src_path = root / rel
            if not src_path.exists():
                if rel == "LICENSE":
                    continue
                raise FileNotFoundError(f"Required bundle item missing: {src_path}")
            tf.add(src_path, arcname=rel, filter=_tar_filter)
    return out_path


def _colab_base_cmd(colab_bin: str, cfg_path: Path) -> list[str]:
    return [colab_bin, "--auth=oauth2", "--config", str(cfg_path)]


def _build_new_cmd(colab_bin: str, cfg_path: Path, name: str, gpu: str, high_mem: bool) -> list[str]:
    cmd = [*_colab_base_cmd(colab_bin, cfg_path), "new", "-s", name]
    if gpu != "none":
        cmd.extend(["--gpu", gpu])
    if high_mem and gpu != "L4":
        cmd.append("--high-mem")
    return cmd


def _gpu_fallback_chain(gpu: str) -> list[str]:
    if gpu == "G4":
        return ["G4", "L4", "T4", "none"]
    if gpu == "L4":
        return ["L4", "G4", "T4", "none"]
    if gpu == "A100":
        return ["A100", "L4", "G4", "T4", "none"]
    if gpu == "T4":
        return ["T4", "none"]
    return ["none"]


_DEFAULT_OUT_BY_TRAINER = {
    "train_ppo_history": "checkpoints/ppo_hist.pt",
    "train_sac": "checkpoints/sac.pt",
    "train_td3": "checkpoints/td3.pt",
}


def _resolve_out_arg(script: str, args_list: list[str]) -> str:
    cfg_path: str | None = None
    for i, tok in enumerate(args_list):
        if tok == "--out" and i + 1 < len(args_list):
            return args_list[i + 1]
        if tok.startswith("--out="):
            return tok.split("=", 1)[1]
        if tok == "--config" and i + 1 < len(args_list):
            cfg_path = args_list[i + 1]
        elif tok.startswith("--config="):
            cfg_path = tok.split("=", 1)[1]
    if cfg_path is not None:
        candidate = Path(cfg_path) if Path(cfg_path).is_absolute() else (_REPO_ROOT / cfg_path)
        if candidate.exists():
            import yaml

            raw = yaml.safe_load(candidate.read_text(encoding="utf-8")) or {}
            if isinstance(raw, dict) and raw.get("out"):
                return str(raw["out"])
    stem = Path(script).stem
    if stem in _DEFAULT_OUT_BY_TRAINER:
        return _DEFAULT_OUT_BY_TRAINER[stem]
    return "checkpoints/ppo_hist.pt" if "ppo_history" in stem else "checkpoints/ppo.pt"


def _build_remote_driver(
    *,
    name: str,
    script: str,
    script_args: list[str],
    upload_ckpt: str | None,
) -> str:
    out_rel = _resolve_out_arg(script, script_args)
    ckpt_basename = Path(upload_ckpt).name if upload_ckpt else ""
    ckpt_rel = (
        upload_ckpt
        if upload_ckpt and not Path(upload_ckpt).is_absolute()
        else ckpt_basename
    )
    return f'''import glob
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

WORK = Path("/content/work")
OUT_DIR = WORK / "out"
WORK.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

bundle_tar = Path("/content/bundle.tar.gz")
with tarfile.open(bundle_tar, "r:gz") as tf:
    tf.extractall(WORK)

uploaded_src = Path("/content/uploaded_ckpt.pt")
if uploaded_src.exists():
    targets = []
    if {ckpt_rel!r}:
        targets.append(WORK / {ckpt_rel!r})
    if {ckpt_basename!r}:
        targets.append(WORK / {ckpt_basename!r})
    for dst in targets:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(uploaded_src, dst)

raw_args = {script_args!r}
resolved_args = []
auto_envs = str(min(16, os.cpu_count() or 1))
i = 0
while i < len(raw_args):
    tok = raw_args[i]
    if tok == "--num-envs" and i + 1 < len(raw_args) and raw_args[i + 1] == "auto":
        resolved_args.extend(["--num-envs", auto_envs])
        i += 2
        continue
    if tok == "--num-envs=auto":
        resolved_args.append(f"--num-envs={{auto_envs}}")
        i += 1
        continue
    resolved_args.append(tok)
    i += 1

uv_bin = shutil.which("uv")
if uv_bin:
    uv_cmd = [uv_bin]
else:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
    uv_cmd = [sys.executable, "-m", "uv"]

has_gpu = bool(shutil.which("nvidia-smi")) and (
    subprocess.run(["nvidia-smi"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
)
env = os.environ.copy()
if has_gpu:
    env.setdefault("MUJOCO_GL", "egl")
else:
    env.pop("MUJOCO_GL", None)
env["PYTHONUNBUFFERED"] = "1"

log_path = OUT_DIR / "{name}.log"

def run_stream(cmd, log_fp):
    print(f"[remote] $ {{' '.join(cmd)}}", flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=str(WORK),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        log_fp.write(line)
        log_fp.flush()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed with exit code {{rc}}: {{cmd}}")

with open(log_path, "w", encoding="utf-8") as log_fp:
    run_stream([*uv_cmd, "sync", "--frozen"], log_fp)
    run_stream([*uv_cmd, "run", "--no-sync", "python", {script!r}, *resolved_args], log_fp)

out_spec = Path({out_rel!r})
out_abs = out_spec if out_spec.is_absolute() else (WORK / out_spec)
pattern = str(out_abs.parent / f"{{out_abs.stem}}*")
artifacts = sorted(p for p in glob.glob(pattern) if Path(p).is_file())
if str(log_path) not in artifacts:
    artifacts.append(str(log_path))

manifest_path = OUT_DIR / "manifest.txt"
manifest_path.write_text("\\n".join(artifacts) + "\\n", encoding="utf-8")
print(f"[remote] Wrote {{len(artifacts)}} artifacts to {{manifest_path}}", flush=True)
print("COLAB_JOB_OK", flush=True)
'''


def _run_cmd(cmd: Sequence[str], *, timeout: float | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    print(f"[colab_runner] $ {' '.join(cmd)}", flush=True)
    return subprocess.run(list(cmd), text=True, timeout=timeout, check=check)


def _run_streaming_capture(cmd: Sequence[str]) -> str:
    print(f"[colab_runner] $ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        list(cmd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    chunks: list[str] = []
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        chunks.append(line)
    rc = proc.wait()
    output = "".join(chunks)
    if rc != 0:
        raise RuntimeError(f"Command failed with exit code {rc}: {' '.join(cmd)}")
    return output


def _stop_session_best_effort(colab_bin: str, cfg_path: Path, name: str) -> None:
    cmd = [*_colab_base_cmd(colab_bin, cfg_path), "stop", "-s", name]
    try:
        _run_cmd(cmd, timeout=30, check=False)
    except Exception as exc:
        print(f"[colab_runner] Warning: stop -s {name} raised {exc}", file=sys.stderr, flush=True)


def cmd_launch(args: argparse.Namespace) -> int:
    cfg_dir = Path(args.config_dir)
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = cfg_dir / f"{args.name}.json"
    bundle_path = cfg_dir / f"{args.name}_bundle.tar.gz"
    driver_path = cfg_dir / f"{args.name}_remote.py"
    download_dir = Path(args.download_dir)

    build_source_bundle(_REPO_ROOT, bundle_path)
    script_args = shlex.split(args.args)
    driver_code = _build_remote_driver(
        name=args.name,
        script=args.script,
        script_args=script_args,
        upload_ckpt=args.upload_ckpt,
    )
    driver_path.write_text(driver_code, encoding="utf-8")

    new_cmd = _build_new_cmd(args.colab_bin, cfg_path, args.name, args.gpu, args.high_mem)
    upload_bundle_cmd = [
        *_colab_base_cmd(args.colab_bin, cfg_path),
        "upload",
        "-s",
        args.name,
        str(bundle_path),
        "/content/bundle.tar.gz",
    ]
    upload_ckpt_cmd = (
        [
            *_colab_base_cmd(args.colab_bin, cfg_path),
            "upload",
            "-s",
            args.name,
            str(args.upload_ckpt),
            "/content/uploaded_ckpt.pt",
        ]
        if args.upload_ckpt
        else None
    )
    exec_cmd = [
        *_colab_base_cmd(args.colab_bin, cfg_path),
        "exec",
        "-s",
        args.name,
        "--timeout",
        "0",
        "-f",
        str(driver_path),
    ]
    manifest_local = download_dir / f"{args.name}_manifest.txt"
    dl_manifest_cmd = [
        *_colab_base_cmd(args.colab_bin, cfg_path),
        "download",
        "-s",
        args.name,
        "/content/work/out/manifest.txt",
        str(manifest_local),
    ]
    stop_cmd = [*_colab_base_cmd(args.colab_bin, cfg_path), "stop", "-s", args.name]

    if args.dry_run:
        print(f"[dry-run] bundle: {bundle_path}")
        print(f"[dry-run] driver: {driver_path}")
        print(f"[dry-run] fallback_gpus: {_gpu_fallback_chain(args.gpu)}")
        for cmd in (new_cmd, upload_bundle_cmd, upload_ckpt_cmd, exec_cmd, dl_manifest_cmd, stop_cmd):
            if cmd is not None:
                print(f"[dry-run] $ {' '.join(cmd)}")
        return 0

    download_dir.mkdir(parents=True, exist_ok=True)
    if args.upload_ckpt and not Path(args.upload_ckpt).exists():
        raise FileNotFoundError(f"Checkpoint to upload not found: {args.upload_ckpt}")

    provisioned = False
    try:
        chain = _gpu_fallback_chain(args.gpu)
        for idx, cand_gpu in enumerate(chain):
            cand_cmd = _build_new_cmd(args.colab_bin, cfg_path, args.name, cand_gpu, args.high_mem)
            try:
                _run_cmd(cand_cmd, timeout=PROVISION_TIMEOUT_S, check=True)
                provisioned = True
                break
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
                print(
                    f"[colab_runner] Provisioning with gpu={cand_gpu} failed ({exc}); stopping before fallback...",
                    file=sys.stderr,
                    flush=True,
                )
                _stop_session_best_effort(args.colab_bin, cfg_path, args.name)
                if idx == len(chain) - 1:
                    raise RuntimeError(f"Failed to provision Colab session {args.name!r}") from exc

        if not provisioned:
            raise RuntimeError(f"Failed to provision Colab session {args.name!r}")

        _run_cmd(upload_bundle_cmd, check=True)
        if upload_ckpt_cmd is not None:
            _run_cmd(upload_ckpt_cmd, check=True)

        exec_out = _run_streaming_capture(exec_cmd)
        if "COLAB_JOB_OK" not in exec_out:
            raise RuntimeError("Remote execution did not emit COLAB_JOB_OK sentinel")

        _run_cmd(dl_manifest_cmd, check=True)
        remote_paths = [
            line.strip()
            for line in manifest_local.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for remote_path in remote_paths:
            local_dst = download_dir / Path(remote_path).name
            _run_cmd(
                [
                    *_colab_base_cmd(args.colab_bin, cfg_path),
                    "download",
                    "-s",
                    args.name,
                    remote_path,
                    str(local_dst),
                ],
                check=True,
            )
    finally:
        _stop_session_best_effort(args.colab_bin, cfg_path, args.name)
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    cfg_dir = Path(args.config_dir)
    cfg_files = sorted(cfg_dir.glob("*.json")) if cfg_dir.exists() else []
    if not cfg_files:
        print(f"No session config files found in {cfg_dir}", flush=True)
        return 0
    for cfg_file in cfg_files:
        print(f"=== {cfg_file} ===", flush=True)
        _run_cmd([*_colab_base_cmd(args.colab_bin, cfg_file), "sessions"], check=False)
    return 0


def cmd_stop_all(args: argparse.Namespace) -> int:
    cfg_dir = Path(args.config_dir)
    cfg_files = sorted(cfg_dir.glob("*.json")) if cfg_dir.exists() else []
    if not cfg_files:
        print(f"No session config files found in {cfg_dir}", flush=True)
        return 0
    for cfg_file in cfg_files:
        try:
            raw = json.loads(cfg_file.read_text(encoding="utf-8"))
        except Exception:
            raw = {}
        session_names = list(raw.keys()) if isinstance(raw, dict) and raw else [cfg_file.stem]
        for sname in session_names:
            _stop_session_best_effort(args.colab_bin, cfg_file, str(sname))
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Orchestrate parallel training jobs on Google Colab.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_launch = sub.add_parser("launch", help="Launch one isolated Colab training job.")
    p_launch.add_argument("--name", required=True, help="Session name.")
    p_launch.add_argument("--gpu", choices=["L4", "G4", "T4", "A100", "none"], default="none")
    p_launch.add_argument("--high-mem", action="store_true")
    p_launch.add_argument("--script", required=True, help="Repo-relative script path, e.g. scripts/train.py.")
    p_launch.add_argument("--args", default="", help="Quoted CLI arguments passed to --script.")
    p_launch.add_argument("--upload-ckpt", default=None, help="Optional local .pt checkpoint to upload.")
    p_launch.add_argument("--download-dir", default="checkpoints/colab", help="Local directory for artifacts/logs.")
    p_launch.add_argument("--config-dir", default="/tmp/colab_jobs", help="Directory for isolated colab session configs.")
    p_launch.add_argument("--dry-run", action="store_true", help="Build bundle and print commands without calling colab.")
    p_launch.add_argument("--colab-bin", default=COLAB_BIN, help="Path to colab CLI binary.")

    p_status = sub.add_parser("status", help="Show active sessions across --config-dir/*.json.")
    p_status.add_argument("--config-dir", default="/tmp/colab_jobs")
    p_status.add_argument("--colab-bin", default=COLAB_BIN)

    p_stop = sub.add_parser("stop-all", help="Stop every session recorded in --config-dir/*.json.")
    p_stop.add_argument("--config-dir", default="/tmp/colab_jobs")
    p_stop.add_argument("--colab-bin", default=COLAB_BIN)

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.command == "launch":
        raise SystemExit(cmd_launch(args))
    if args.command == "status":
        raise SystemExit(cmd_status(args))
    if args.command == "stop-all":
        raise SystemExit(cmd_stop_all(args))
    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
