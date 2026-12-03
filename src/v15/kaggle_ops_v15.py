"""Deterministic V15 Kaggle packaging, quota-guarded launch and verified collection."""
from __future__ import annotations

import ast
import base64
import csv
import errno
import fcntl
import hashlib
import io
import json
import math
import os
import re
import shutil
import sys
import threading
import time
import zipfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from src.v14 import kaggle_ops as v14

try:
    from . import config
except ImportError:
    config = None

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRATCH_ROOT = getattr(config, "V15_SCRATCH_ROOT", Path("<EXTERNAL_VOLUME> volume/v15"))
QUOTA_LOG_PATH = getattr(config, "V15_QUOTA_LOG_PATH", REPO_ROOT / "experiments/v15/quota_log.jsonl")
RESERVE_HOURS = getattr(config, "KAGGLE_RESERVE_HOURS_PER_ACCOUNT", 1.0)
_SCRATCH_LOCK = threading.RLock()


@contextmanager
def _v14_scratch():
    # The V14 functions look up these constants at call time and do not accept a scratch parameter.
    paths = {"SCRATCH_ROOT": SCRATCH_ROOT, "LOCKS_DIR": SCRATCH_ROOT / "locks",
             "DOWNLOADS_DIR": SCRATCH_ROOT / "kaggle_downloads", "UV_CACHE_DIR": SCRATCH_ROOT / "uv_cache",
             "TMP_DIR": SCRATCH_ROOT / "tmp"}
    with _SCRATCH_LOCK:
        old = {key: getattr(v14, key) for key in paths}
        try:
            for key, value in paths.items():
                setattr(v14, key, value)
            yield
        finally:
            for key, value in old.items():
                setattr(v14, key, value)


def kaggle_env(account):
    with _v14_scratch():
        return v14.kaggle_env(account)


def run_uvx_kaggle(account, args, *, check=True):
    with _v14_scratch():
        return v14.run_uvx_kaggle(account, args, check=check)


def verify_account_and_quota(account):
    with _v14_scratch():
        return v14.verify_account_and_quota(account)


@contextmanager
def job_lock(name):
    with _v14_scratch():
        lock = v14.job_lock(name)
        path = lock.__enter__()
    try:
        yield path
    finally:
        lock.__exit__(None, None, None)


parse_kernel_status = v14.parse_kernel_status


def get_kernel_status(account, slug):
    with _v14_scratch():
        return v14.get_kernel_status(account, slug)


def poll_until_done(jobs, **kwargs):
    with _v14_scratch():
        return v14.poll_until_done(jobs, **kwargs)


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path, value):
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def _quota_snapshot(account, info, event):
    try:
        from .tracking import log_quota_snapshot
    except ImportError:
        log_quota_snapshot = None
    if log_quota_snapshot:
        log_quota_snapshot(account, info, event, log_path=QUOTA_LOG_PATH)
        return
    QUOTA_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with QUOTA_LOG_PATH.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.write(json.dumps({"timestamp": datetime.now(timezone.utc).isoformat(),
                                 "account": account, "event": event, "info": info}) + "\n")


def build_v15_zip_bytes(repo_root):
    root = Path(repo_root).resolve()
    files = {}
    root_init = root / "src/__init__.py"
    files["src/__init__.py"] = root_init.read_bytes() if root_init.is_file() else b""
    for package in ("v14", "v15"):
        directory = root / "src" / package
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        for path in directory.rglob("*"):
            if path.suffix in {".py", ".json", ".txt"} and "__pycache__" not in path.parts and path.is_file():
                files[path.relative_to(root).as_posix()] = path.read_bytes()
        files.setdefault(f"src/{package}/__init__.py", b"")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w") as archive:
        for name, content in sorted(files.items()):
            entry = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, content, zipfile.ZIP_DEFLATED, compresslevel=9)
    return buffer.getvalue()


# Keep the inherited Kaggle image compatibility checks and DDP launch command.
_BOOTSTRAP = (
    v14.BOOTSTRAP_TEMPLATE.replace("Kaggle V14", "Kaggle V15")
    .replace('os.environ["WANDB_DIR"] = "/kaggle/working/production"',
             'os.environ["WANDB_DIR"] = "/kaggle/working"')
    .replace('    if code_root.exists():\n        shutil.rmtree(code_root)\n', "")
)


def _kernel_id(account, slug):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", account) or not re.fullmatch(r"[a-z0-9-]+", slug):
        raise ValueError("Expected a Kaggle account and a plain lowercase slug")
    return f"{account}/{slug}"


def package_v15_kaggle_job(*, repo_root=REPO_ROOT, stage_dir, account, slug, title,
                           entry_module="src.v15.train", entry_args=(), enable_gpu=True,
                           machine_shape="NvidiaTeslaT4", enable_internet=True,
                           dataset_sources=v14.DEFAULT_DATASETS, kernel_sources=(),
                           extra_pip_packages=None, use_ddp=False):
    """Write the immutable files needed for a private Kaggle kernel."""
    kernel_id = _kernel_id(account, slug)
    if v14._slugify_kaggle_title(title) != slug:
        raise ValueError(f"Kaggle title {title!r} does not produce slug {slug!r}")
    if use_ddp and not enable_gpu:
        raise ValueError("DDP requires enable_gpu=True")
    if not entry_module.startswith("src.v15."):
        raise ValueError("Expected a src.v15 entry module")
    payload = build_v15_zip_bytes(repo_root)
    payload_sha256 = hashlib.sha256(payload).hexdigest()
    entry_args = list(entry_args)
    script = _BOOTSTRAP.format(
        job_name=slug, payload_b64=base64.b64encode(payload).decode(), payload_sha256=payload_sha256,
        entry_module=entry_module, entry_args=entry_args, extra_pip_packages=list(extra_pip_packages or []),
        use_ddp=bool(use_ddp),
    )
    ast.parse(script)
    script_bytes = script.encode()
    if len(script_bytes) >= 1_000_000:
        raise ValueError(f"V15 Kaggle bootstrap is {len(script_bytes)} bytes and must be under 1,000,000")
    stage = Path(stage_dir).resolve()
    stage.mkdir(parents=True, exist_ok=True)
    with job_lock(f"stage__{account}__{slug}"):
        if any(stage.iterdir()):
            raise FileExistsError(f"Expected an empty stage directory, got {stage}")
        (stage / "train.py").write_bytes(script_bytes)
        metadata = {
            "id": kernel_id, "title": title, "code_file": "train.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": bool(enable_gpu),
            "enable_internet": bool(enable_internet), "dataset_sources": list(dataset_sources),
            "competition_sources": [], "kernel_sources": list(kernel_sources),
        }
        if enable_gpu and machine_shape:
            metadata["machine_shape"] = machine_shape
        metadata_path = stage / "kernel-metadata.json"
        _atomic_json(metadata_path, metadata)
        plan = {
            "account": account, "slug": slug, "kernel_id": kernel_id, "entry_module": entry_module,
            "entry_args": entry_args, "enable_gpu": bool(enable_gpu), "use_ddp": bool(use_ddp),
            "machine_shape": machine_shape if enable_gpu else "cpu", "dataset_sources": metadata["dataset_sources"],
            "kernel_sources": metadata["kernel_sources"], "payload_sha256": payload_sha256,
            "train_py_bytes": len(script_bytes), "train_py_sha256": hashlib.sha256(script_bytes).hexdigest(),
            "metadata_sha256": _hash(metadata_path),
        }
        _atomic_json(stage / "plan.json", plan)
    return plan


def _available_hours(quota):
    if {"total_allowed_raw", "time_used_raw"} <= quota.keys():
        remaining = (v14.parse_quota_seconds(quota["total_allowed_raw"]) -
                     v14.parse_quota_seconds(quota["time_used_raw"])) / 3600
    else:
        remaining = float(quota["remaining_hours"])
    reserved = (v14.parse_quota_seconds(quota["time_reserved_raw"]) / 3600
                if "time_reserved_raw" in quota else float(quota.get("reserved_hours", 0)))
    if not math.isfinite(remaining) or not math.isfinite(reserved) or reserved < 0:
        raise ValueError("Invalid live Kaggle quota response")
    return remaining - reserved


def push_v15_job(stage_dir, *, planned_cap_hours: float, reserve_hours: float = RESERVE_HOURS,
                 event: str = "push"):
    """Serialize launch checks per account and persist the request before pushing."""
    if not math.isfinite(planned_cap_hours) or planned_cap_hours <= 0:
        raise ValueError("planned_cap_hours must be positive and finite")
    if not math.isfinite(reserve_hours) or reserve_hours < RESERVE_HOURS:
        raise ValueError(f"reserve_hours must be at least {RESERVE_HOURS}")
    stage = Path(stage_dir).resolve()
    plan = json.loads((stage / "plan.json").read_text())
    account, slug = plan["account"], plan["slug"]
    kernel = _kernel_id(account, slug)
    marker = stage / f"launch_{slug}.json"
    with job_lock(f"launch__{account}"):
        for name, key in (("train.py", "train_py_sha256"), ("kernel-metadata.json", "metadata_sha256")):
            if _hash(stage / name) != plan[key]:
                raise RuntimeError(f"{name} drifted from the immutable plan")
        metadata = json.loads((stage / "kernel-metadata.json").read_text())
        if metadata["id"] != kernel or metadata["is_private"] is not True:
            raise ValueError("Launch metadata must match the private kernel ID")
        if marker.exists():
            old = json.loads(marker.read_text())
            if old["status"] == "PUSH_ACCEPTED":
                return old
            raise RuntimeError(f"Launch already attempted for {kernel}. Inspect {marker} and the remote status.")
        quota = verify_account_and_quota(account)
        if quota.get("username", account) != account:
            raise RuntimeError("Live quota response belongs to a different Kaggle account")
        available = _available_hours(quota)
        _quota_snapshot(account, {
            **quota, "slug": slug, "planned_cap_hours": planned_cap_hours, "reserve_hours": reserve_hours,
            "available_hours_after_reservations": available,
        }, event)
        if available - reserve_hours + 1e-9 < planned_cap_hours:
            raise RuntimeError(
                f"Quota guard refused {kernel}: {available:.3f} h available, "
                f"{planned_cap_hours:.3f} h planned and {reserve_hours:.3f} h reserved"
            )
        listed = run_uvx_kaggle(account, ["kernels", "list", "--mine", "--search", slug, "--csv"])
        if any(row and row[0].strip() == kernel for row in csv.reader(listed.stdout.splitlines())):
            raise FileExistsError(f"Remote Kaggle kernel already exists: {kernel}")
        request = {"status": "PUSH_REQUESTED", "account": account, "slug": slug,
                   "planned_cap_hours": planned_cap_hours, "quota": quota}
        _atomic_json(marker, request)
        result = run_uvx_kaggle(account, ["kernels", "push", "-p", str(stage)], check=False)
        accepted = result.returncode == 0 and "successfully pushed" in result.stdout.lower()
        response = {**request, "status": "PUSH_ACCEPTED" if accepted else "PUSH_NOT_ACCEPTED",
                    "returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}
        _atomic_json(marker, response)
        if not accepted:
            raise RuntimeError(f"Kaggle push failed for {kernel}: {result.stdout}\n{result.stderr}")
        return response


def download_and_verify_v15_outputs(account, slug, dest_dir, *, include_wandb=True, include_ckpts=False):
    kernel = _kernel_id(account, slug)
    destination = Path(dest_dir).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    production = r"production/.*" if include_ckpts else r"production/(?!.*\.(?:pt|pth|ckpt|safetensors)$).*"
    components = [production, rf"{re.escape(slug)}\.log"]
    if include_wandb:
        components.append(r"wandb/.*")
    pattern = "^(?:" + "|".join(components) + ")$"
    marker = destination / f"download_{slug}.json"
    with job_lock(f"download__{account}__{slug}"):
        _atomic_json(marker, {"status": "DOWNLOAD_REQUESTED", "kernel_id": kernel})
        try:
            run_uvx_kaggle(account, [
                "kernels", "output", kernel, "-p", str(destination), "--page-size", "200",
                "--file-pattern", pattern, "-q",
            ])
            complete = json.loads((destination / "production/complete.json").read_text())
            if not complete.get("hashes") or not isinstance(complete["hashes"], dict):
                raise ValueError("Completion manifest must contain artifact hashes")
            verified = {}
            for relative, expected in complete["hashes"].items():
                path = (destination / relative).resolve()
                if not path.is_relative_to(destination) or Path(relative).is_absolute():
                    raise ValueError(f"Unsafe artifact path {relative!r}")
                if re.fullmatch(pattern, relative) is None:
                    continue
                actual = _hash(path)
                if actual != expected:
                    raise RuntimeError(f"SHA-256 mismatch for {relative}: {actual} != {expected}")
                verified[relative] = actual
            if not any(name.startswith("production/") for name in verified):
                raise ValueError("Completion manifest verifies no requested production deliverables")
            log_path = destination / f"{slug}.log"
            if not log_path.is_file():
                raise FileNotFoundError(log_path)
            if include_wandb:
                runs = sorted((destination / "wandb").glob("offline-run-*"))
                if not runs:
                    raise FileNotFoundError("Offline W&B run missing from Kaggle output")
                for run_dir in runs:
                    for filename in ("config.yaml", "wandb-summary.json"):
                        if not (run_dir / "files" / filename).is_file():
                            raise FileNotFoundError(run_dir / "files" / filename)
                    if not list(run_dir.glob("run-*.wandb")):
                        raise FileNotFoundError(f"W&B stream missing from {run_dir}")
            wall_minutes = None
            try:
                events = json.loads(log_path.read_text())
                if isinstance(events, list) and events:
                    wall_minutes = float(events[-1]["time"]) / 60
            except (ValueError, TypeError, KeyError):
                pass
            result = {"status": "VERIFIED", "account": account, "slug": slug, "wall_minutes": wall_minutes,
                      "verified_files": verified, "complete": complete}
            _atomic_json(marker, result)
        except Exception as exc:
            _atomic_json(marker, {"status": "DOWNLOAD_FAILED", "kernel_id": kernel, "error": str(exc)})
            raise
        finally:
            # Preserve an active download/integrity exception if the quota service also fails.
            active_error = sys.exc_info()[1]
            try:
                quota = verify_account_and_quota(account)
                _quota_snapshot(account, {**quota, "slug": slug}, "post_job")
            except Exception as quota_error:
                if active_error is None:
                    raise
                if hasattr(active_error, "add_note"):
                    active_error.add_note(f"Post-job quota check also failed: {quota_error}")
    return result


def _dataset_state(account, slug):
    code = f"""
import json
from requests import HTTPError
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest
api = KaggleApi()
api.authenticate()
assert api.config_values.get("username") == {account!r}
request = ApiGetDatasetRequest()
request.owner_slug = {account!r}
request.dataset_slug = {slug!r}
try:
    with api.build_kaggle_client() as client:
        dataset = client.datasets.dataset_api_client.get_dataset(request)
except HTTPError as exc:
    if exc.response is None or exc.response.status_code not in (403, 404):
        raise
    print("null")
else:
    print(json.dumps({{"isPrivate": dataset.is_private, "version": dataset.current_version_number,
                      "status": api.dataset_status({f"{account}/{slug}"!r})}}))
"""
    with _v14_scratch():
        result = v14.run_uvx_python(account, code)
    return json.loads(result.strip().splitlines()[-1])


def stage_and_upload_private_dataset(*, account, slug, title, files, stage_dir=None,
                                     version_notes="V15 verified dataset", license_name="other",
                                     poll_interval_sec=10, timeout_sec=1800, rename_tar_to_bin=False):
    """Hard-link flat inputs into a private Kaggle dataset and confirm the new version is ready.

    Kaggle Datasets auto-extract ``.tar`` uploads, which destroys byte-offset shard indices.
    ``rename_tar_to_bin=True`` stages every ``<name>.tar`` as ``<name>.tar.bin`` to keep it opaque.
    """
    kernel = _kernel_id(account, slug)
    if poll_interval_sec <= 0 or timeout_sec <= 0:
        raise ValueError("Dataset polling interval and timeout must be positive")
    sources = files.items() if isinstance(files, dict) else ((Path(path).name, path) for path in files)
    mapped = {}
    for name, source in sources:
        path = Path(source).resolve(strict=True)
        if Path(name).name != name or name in {"", ".", "..", "dataset-metadata.json"} or name in mapped:
            raise ValueError(f"Stage files require unique, flat names: {name!r}")
        if not path.is_file():
            raise ValueError(f"Expected a regular shard or manifest file: {path}")
        mapped[name] = path
    if not mapped:
        raise ValueError("No files were provided for private dataset upload")
    scratch = SCRATCH_ROOT / "kaggle_stages"
    scratch.mkdir(parents=True, exist_ok=True)
    permanent_stage = Path(stage_dir).resolve() if stage_dir else None
    if permanent_stage:
        permanent_stage.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f"{slug}-", dir=permanent_stage or scratch) as staging:
        stage = Path(staging)
        with job_lock(f"dataset__{account}__{slug}"):
            before = _dataset_state(account, slug)
            if before and (before["isPrivate"] is not True or before["status"] != "ready"):
                raise RuntimeError(f"Refusing to version a public or non-ready dataset: {kernel}")
            for name, source in mapped.items():
                staged_name = f"{name}.bin" if rename_tar_to_bin and name.endswith(".tar") else name
                if (stage / staged_name).exists():
                    raise ValueError(f"Stage name collision after .tar -> .tar.bin rename: {staged_name!r}")
                try:
                    os.link(source, stage / staged_name)
                except OSError as exc:
                    if exc.errno != errno.EXDEV:
                        raise
                    # Cross-volume staging cannot hard-link; fall back to a real copy.
                    shutil.copy2(source, stage / staged_name)
            _atomic_json(stage / "dataset-metadata.json", {
                "id": kernel, "title": title, "licenses": [{"name": license_name}], "isPrivate": True,
            })
            command = ["datasets", "version", "-m", version_notes] if before else ["datasets", "create"]
            run_uvx_kaggle(account, [*command, "-p", str(stage), "--keep-tabular"])
            old_version = int(before["version"]) if before else 0
            deadline = time.monotonic() + timeout_sec
            while time.monotonic() < deadline:
                after = _dataset_state(account, slug)
                if after:
                    if after["isPrivate"] is not True:
                        raise RuntimeError(f"Kaggle did not preserve private visibility for {kernel}")
                    if after["status"] in {"error", "failed", "deleted"}:
                        raise RuntimeError(f"Kaggle rejected dataset {kernel}: {after}")
                    if after["status"] == "ready" and int(after["version"]) > old_version:
                        return {"id": kernel, **after}
                time.sleep(min(poll_interval_sec, max(0, deadline - time.monotonic())))
            raise TimeoutError(f"Kaggle dataset {kernel} did not publish a new ready version")


def stage_codec_bank_dataset(*, bank_dir, account, slug, title, version_notes="V15 verified codec bank",
                             stage_dir=None, poll_interval_sec=10, timeout_sec=1800):
    """Upload a verified codec bank as a flat private dataset whose ``.tar`` shards ship as ``.tar.bin``.

    ``src.v15.train._portable_table`` resolves ``shard_path`` entries to the flat ``.tar.bin`` files.
    """
    root = Path(bank_dir).resolve(strict=True)
    report_path, complete_path = root / "verify_report.json", root / "complete.json"
    if not report_path.is_file() or json.loads(report_path.read_text()).get("status") != "verified":
        raise ValueError(f"Codec bank is not verified: {report_path}")
    if not complete_path.is_file():
        raise FileNotFoundError(complete_path)
    complete = json.loads(complete_path.read_text())
    files = complete.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("complete.json must list the bank files")
    mapped = {}

    def add(name, source):
        if name in mapped:
            raise ValueError(f"Flat dataset name collision: {name!r}")
        mapped[name] = source

    for relative, expected in sorted(files.items()):
        path = (root / relative).resolve()
        if Path(relative).is_absolute() or not path.is_relative_to(root):
            raise ValueError(f"Unsafe codec bank path {relative!r}")
        if not path.is_file() or path.is_symlink() or _hash(path) != expected:
            raise RuntimeError(f"Codec bank file is missing or fails its SHA-256: {relative}")
        if relative in {"complete.json", "verify_report.json"}:
            continue
        base = Path(relative).name
        add(f"{base}.bin" if base.endswith(".tar") else base, path)
    add("complete.json", complete_path)
    add("verify_report.json", report_path)
    result = stage_and_upload_private_dataset(
        account=account, slug=slug, title=title, files=mapped, stage_dir=stage_dir,
        version_notes=version_notes, poll_interval_sec=poll_interval_sec, timeout_sec=timeout_sec,
        rename_tar_to_bin=False,
    )
    return {**result, "staged_files": sorted(mapped)}
