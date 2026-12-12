"""Deterministic V16 Kaggle packaging, dual-account quota guard, and verified artifact collection."""
from __future__ import annotations

import ast
import base64
import csv
import errno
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
from pathlib import Path
from tempfile import TemporaryDirectory

from src.v14 import kaggle_ops as v14
from src.v15 import kaggle_ops_v15 as v15

from .config import (
    CONFIRM_QUOTA_RESERVE_PER_ACCOUNT_HOURS,
    CONFIRM_QUOTA_RESERVE_TOTAL_HOURS,
    KAGGLE_RESERVE_HOURS_PER_ACCOUNT,
    REPO_ROOT,
    V16_QUOTA_LOG_PATH,
    V16_SCRATCH_ROOT,
)
from .tracking import log_quota_snapshot

SCRATCH_ROOT = V16_SCRATCH_ROOT
QUOTA_LOG_PATH = V16_QUOTA_LOG_PATH
RESERVE_HOURS = KAGGLE_RESERVE_HOURS_PER_ACCOUNT
_SCRATCH_LOCK = threading.RLock()


@contextmanager
def _v16_scratch():
    paths = {
        "SCRATCH_ROOT": SCRATCH_ROOT,
        "LOCKS_DIR": SCRATCH_ROOT / "locks",
        "DOWNLOADS_DIR": SCRATCH_ROOT / "kaggle_downloads",
        "UV_CACHE_DIR": SCRATCH_ROOT / "uv_cache",
        "TMP_DIR": SCRATCH_ROOT / "tmp",
    }
    with _SCRATCH_LOCK:
        old_v14 = {key: getattr(v14, key) for key in paths}
        old_v15 = (v15.SCRATCH_ROOT, v15.QUOTA_LOG_PATH)
        try:
            for key, value in paths.items():
                setattr(v14, key, value)
            v15.SCRATCH_ROOT = SCRATCH_ROOT
            v15.QUOTA_LOG_PATH = QUOTA_LOG_PATH
            yield
        finally:
            for key, value in old_v14.items():
                setattr(v14, key, value)
            v15.SCRATCH_ROOT, v15.QUOTA_LOG_PATH = old_v15


def kaggle_env(account: str) -> dict[str, str]:
    with _v16_scratch():
        return v14.kaggle_env(account)


def run_uvx_kaggle(account: str, args: list[str], *, check: bool = True):
    with _v16_scratch():
        return v14.run_uvx_kaggle(account, args, check=check)


def verify_account_and_quota(account: str):
    with _v16_scratch():
        return v14.verify_account_and_quota(account)


def verify_both_accounts_quota() -> dict[str, dict]:
    return {acct: verify_account_and_quota(acct) for acct in ("<ACCOUNT_SLUG>", "<KAGGLE_ACCOUNT_ALT>")}


@contextmanager
def job_lock(name: str):
    with _v16_scratch():
        lock = v14.job_lock(name)
        path = lock.__enter__()
    try:
        yield path
    finally:
        lock.__exit__(None, None, None)


parse_kernel_status = v14.parse_kernel_status


def get_kernel_status(account: str, slug: str) -> str:
    with _v16_scratch():
        return v14.get_kernel_status(account, slug)


def stream_v16_logs(account: str, slug: str, timeout_sec: int = 5, tail_chars: int = 4000) -> str:
    """Safely stream the tail of live stdout/stderr from a running/finished Kaggle kernel."""
    code = f"""
import signal
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types import kernels_api_service as kt

api = KaggleApi()
api.authenticate()
chunks = []
try:
    with api.build_kaggle_client() as client:
        req = kt.ApiGetKernelSessionLogsStreamRequest()
        req.user_name = {account!r}
        req.kernel_slug = {slug!r}
        resp = client.kernels.kernels_api_client.get_kernel_session_logs_stream(req)
        def _on_alarm(sig, frm):
            raise TimeoutError()
        signal.signal(signal.SIGALRM, _on_alarm)
        signal.alarm({max(1, int(timeout_sec))})
        try:
            for ch in resp.iter_content(chunk_size=1024):
                if ch:
                    chunks.append(ch)
        except Exception:
            pass
        finally:
            signal.alarm(0)
except Exception as exc:
    print(f"[stream_v16_logs error: {{exc}}]")
txt = b"".join(chunks).decode("utf-8", errors="replace")
print(txt[-{int(tail_chars)}:])
"""
    try:
        with _v16_scratch():
            return v14.run_uvx_python(account, code)
    except Exception as exc:
        return f"[stream_v16_logs error: {exc}]"


def poll_until_done(jobs, **kwargs):
    with _v16_scratch():
        return v14.poll_until_done(jobs, **kwargs)


def dataset_state(account: str, slug: str):
    return dataset_state_as(account, account, slug)


def dataset_state_as(reader_account: str, owner_account: str, slug: str) -> dict | None:
    """Query private dataset visibility & readiness for ``owner_account/slug`` authenticated as ``reader_account``."""
    check_files = reader_account != owner_account
    code = f"""
import json
from requests import HTTPError
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest, ApiListDatasetFilesRequest
api = KaggleApi()
api.authenticate()
assert api.config_values.get("username") == {reader_account!r}
request = ApiGetDatasetRequest()
request.owner_slug = {owner_account!r}
request.dataset_slug = {slug!r}
try:
    with api.build_kaggle_client() as client:
        dataset = client.datasets.dataset_api_client.get_dataset(request)
        if {check_files!r}:
            fr = ApiListDatasetFilesRequest()
            fr.owner_slug = {owner_account!r}
            fr.dataset_slug = {slug!r}
            files = client.datasets.dataset_api_client.list_dataset_files(fr)
            n_files = len(files.dataset_files or [])
            status = "ready" if (dataset.current_version_number or 0) >= 1 and n_files > 0 else "not_ready"
        else:
            status = api.dataset_status({f"{owner_account}/{slug}"!r})
except HTTPError as exc:
    if exc.response is None or exc.response.status_code not in (403, 404):
        raise
    print("null")
else:
    print(json.dumps({{"isPrivate": dataset.is_private, "version": dataset.current_version_number, "status": status}}))
"""
    with _v16_scratch():
        result = v14.run_uvx_python(reader_account, code)
    return json.loads(result.strip().splitlines()[-1])


def share_dataset_with_collaborator(
    owner_account: str,
    slug: str,
    collaborator_username: str,
    role: str = "READER",
) -> dict:
    """Grant ``collaborator_username`` access to private ``owner_account/slug`` via Kaggle metadata API."""
    role_key = str(role).upper()
    if role_key not in {"READER", "WRITER", "OWNER", "ADMIN"}:
        raise ValueError(f"Unsupported collaborator role: {role!r}")
    code = f"""
import json
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetMetadataRequest, ApiUpdateDatasetMetadataRequest
from kagglesdk.datasets.types.dataset_types import CollaboratorType, DatasetCollaborator, DatasetSettings, SettingsLicense

api = KaggleApi()
api.authenticate()
assert api.config_values.get("username") == {owner_account!r}
with api.build_kaggle_client() as client:
    get_req = ApiGetDatasetMetadataRequest()
    get_req.owner_slug = {owner_account!r}
    get_req.dataset_slug = {slug!r}
    cur = client.datasets.dataset_api_client.get_dataset_metadata(get_req).info
    settings = DatasetSettings()
    settings.title = cur.title or {slug!r}
    if cur.subtitle:
        settings.subtitle = cur.subtitle
    if cur.description:
        settings.description = cur.description
    settings.is_private = True
    if cur.keywords:
        settings.keywords = list(cur.keywords)
    settings.licenses = []
    for lic in (cur.licenses or []):
        sl = SettingsLicense()
        sl.name = getattr(lic, "name", None) or "other"
        settings.licenses.append(sl)
    if not settings.licenses:
        sl = SettingsLicense()
        sl.name = "other"
        settings.licenses.append(sl)
    existing = list(getattr(cur, "collaborators", None) or [])
    new_collabs = []
    seen = set()
    for c in existing:
        uname = getattr(c, "username", None)
        if uname:
            seen.add(uname)
        new_collabs.append(c)
    if {collaborator_username!r} not in seen:
        c = DatasetCollaborator()
        c.username = {collaborator_username!r}
        c.role = CollaboratorType[{role_key!r}]
        new_collabs.append(c)
    settings.collaborators = new_collabs
    upd = ApiUpdateDatasetMetadataRequest()
    upd.owner_slug = {owner_account!r}
    upd.dataset_slug = {slug!r}
    upd.settings = settings
    resp = client.datasets.dataset_api_client.update_dataset_metadata(upd)
    print(json.dumps({{"errors": list(getattr(resp, "errors", None) or [])}}))
"""
    with _v16_scratch():
        out = v14.run_uvx_python(owner_account, code)
    parsed = json.loads(out.strip().splitlines()[-1])
    if parsed.get("errors"):
        raise RuntimeError(f"Failed sharing {owner_account}/{slug} with {collaborator_username}: {parsed['errors']}")
    verified = dataset_state_as(collaborator_username, owner_account, slug)
    if not verified or verified.get("isPrivate") is not True or verified.get("status") != "ready":
        raise RuntimeError(
            f"Collaborator verification failed for {collaborator_username} on {owner_account}/{slug}: {verified}"
        )
    return {"owner": owner_account, "slug": slug, "collaborator": collaborator_username, "role": role_key, "state": verified}


def stage_and_upload_private_dataset(
    *,
    account: str,
    slug: str,
    title: str,
    files,
    stage_dir=None,
    version_notes: str = "V16 verified dataset",
    license_name: str = "other",
    poll_interval_sec: int = 10,
    timeout_sec: int = 1800,
    rename_tar_to_bin: bool = False,
    share_with: tuple[str, ...] = (),
):
    """Upload flat private dataset with fail-fast CLI error detection and optional collaborator sharing."""
    kernel = v15._kernel_id(account, slug)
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
            before = dataset_state(account, slug)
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
                    shutil.copy2(source, stage / staged_name)
            _atomic_json(stage / "dataset-metadata.json", {
                "id": kernel, "title": title, "licenses": [{"name": license_name}], "isPrivate": True,
            })
            command = ["datasets", "version", "-m", version_notes] if before else ["datasets", "create"]
            res = run_uvx_kaggle(account, [*command, "-p", str(stage), "--keep-tabular"], check=False)
            combined = f"{res.stdout}\n{res.stderr}".strip()
            low = combined.lower()
            if res.returncode != 0 or any(tok in low for tok in ("error", "failed", "cannot create", "not allowed", "already in use")):
                raise RuntimeError(f"Kaggle dataset upload failed for {kernel} (rc={res.returncode}):\n{combined}")
            old_version = int(before["version"]) if before else 0
            deadline = time.monotonic() + timeout_sec
            while time.monotonic() < deadline:
                after = dataset_state(account, slug)
                if after:
                    if after["isPrivate"] is not True:
                        raise RuntimeError(f"Kaggle did not preserve private visibility for {kernel}")
                    if after["status"] in {"error", "failed", "deleted"}:
                        raise RuntimeError(f"Kaggle rejected dataset {kernel}: {after}")
                    if after["status"] == "ready" and int(after["version"]) > old_version:
                        shared = {}
                        for collab in share_with:
                            if collab != account:
                                shared[collab] = share_dataset_with_collaborator(account, slug, collab)
                        return {"id": kernel, **after, "shared": shared}
                time.sleep(min(poll_interval_sec, max(0, deadline - time.monotonic())))
            raise TimeoutError(f"Kaggle dataset {kernel} did not publish a new ready version")


def stage_codec_bank_dataset(
    *,
    bank_dir,
    account: str,
    slug: str,
    title: str,
    version_notes: str = "V16 verified codec bank",
    stage_dir=None,
    poll_interval_sec: int = 10,
    timeout_sec: int = 1800,
    share_with: tuple[str, ...] = (),
):
    """Upload a verified codec bank as a flat private dataset whose ``.tar`` shards ship as ``.tar.bin``."""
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
        account=account,
        slug=slug,
        title=title,
        files=mapped,
        stage_dir=stage_dir,
        version_notes=version_notes,
        poll_interval_sec=poll_interval_sec,
        timeout_sec=timeout_sec,
        rename_tar_to_bin=False,
        share_with=share_with,
    )
    return {**result, "staged_files": sorted(mapped)}


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, value) -> None:
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def build_v16_zip_bytes(repo_root: str | Path = REPO_ROOT, *, include_dev_split: bool = True) -> bytes:
    """Deterministically package src/{v14,v15,v16} (+ optional dev_split.json)."""
    root = Path(repo_root).resolve()
    files: dict[str, bytes] = {}
    root_init = root / "src/__init__.py"
    files["src/__init__.py"] = root_init.read_bytes() if root_init.is_file() else b""
    for package in ("v14", "v15", "v16"):
        directory = root / "src" / package
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        for path in directory.rglob("*"):
            if path.suffix in {".py", ".json", ".txt"} and "__pycache__" not in path.parts and path.is_file():
                files[path.relative_to(root).as_posix()] = path.read_bytes()
        files.setdefault(f"src/{package}/__init__.py", b"")
    if include_dev_split:
        dev_split = root / "experiments/v15/dev_split.json"
        if dev_split.is_file():
            files["experiments/v15/dev_split.json"] = dev_split.read_bytes()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w") as archive:
        for name, content in sorted(files.items()):
            entry = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, content, zipfile.ZIP_DEFLATED, compresslevel=9)
    return buffer.getvalue()


_BOOTSTRAP = (
    v14.BOOTSTRAP_TEMPLATE.replace("Kaggle V14", "Kaggle V16")
    .replace('os.environ["WANDB_DIR"] = "/kaggle/working/production"',
             'os.environ["WANDB_DIR"] = "/kaggle/working"')
    .replace('    if code_root.exists():\n        shutil.rmtree(code_root)\n', "")
)


def package_v16_kaggle_job(
    *,
    repo_root: str | Path = REPO_ROOT,
    stage_dir: str | Path,
    account: str,
    slug: str,
    title: str,
    entry_module: str = "src.v16.train",
    entry_args: list[str] | tuple[str, ...] = (),
    enable_gpu: bool = True,
    machine_shape: str = "NvidiaTeslaT4",
    enable_internet: bool = True,
    dataset_sources: list[str] | tuple[str, ...] = (),
    extra_pip_packages: list[tuple[str, str]] | None = None,
    use_ddp: bool = False,
    include_dev_split: bool = True,
):
    """Create immutable V16 private kernel bundle without kernel_sources."""
    kernel_id = v15._kernel_id(account, slug)
    if v14._slugify_kaggle_title(title) != slug:
        raise ValueError(f"Kaggle title {title!r} does not produce slug {slug!r}")
    if use_ddp and not enable_gpu:
        raise ValueError("DDP requires enable_gpu=True")
    if not entry_module.startswith(("src.v15.", "src.v16.")):
        raise ValueError(f"Expected src.v15.* or src.v16.* entry_module, got {entry_module!r}")
    payload = build_v16_zip_bytes(repo_root, include_dev_split=include_dev_split)
    payload_sha256 = hashlib.sha256(payload).hexdigest()
    entry_args_list = list(entry_args)
    script = _BOOTSTRAP.format(
        job_name=slug,
        payload_b64=base64.b64encode(payload).decode(),
        payload_sha256=payload_sha256,
        entry_module=entry_module,
        entry_args=entry_args_list,
        extra_pip_packages=list(extra_pip_packages or []),
        use_ddp=bool(use_ddp),
    )
    ast.parse(script)
    script_bytes = script.encode("utf-8")
    if len(script_bytes) >= 1_000_000:
        raise ValueError(f"V16 Kaggle bootstrap is {len(script_bytes)} bytes and must be < 1,000,000")
    stage = Path(stage_dir).resolve()
    stage.mkdir(parents=True, exist_ok=True)
    with job_lock(f"stage__{account}__{slug}"):
        if any(stage.iterdir()):
            raise FileExistsError(f"Expected an empty stage directory, got {stage}")
        (stage / "train.py").write_bytes(script_bytes)
        metadata = {
            "id": kernel_id,
            "title": title,
            "code_file": "train.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": bool(enable_gpu),
            "enable_internet": bool(enable_internet),
            "dataset_sources": list(dataset_sources),
            "competition_sources": [],
            "kernel_sources": [],
        }
        if enable_gpu and machine_shape:
            metadata["machine_shape"] = machine_shape
        metadata_path = stage / "kernel-metadata.json"
        _atomic_json(metadata_path, metadata)
        plan = {
            "account": account,
            "slug": slug,
            "kernel_id": kernel_id,
            "entry_module": entry_module,
            "entry_args": entry_args_list,
            "enable_gpu": bool(enable_gpu),
            "use_ddp": bool(use_ddp),
            "machine_shape": machine_shape if enable_gpu else "cpu",
            "dataset_sources": metadata["dataset_sources"],
            "kernel_sources": [],
            "payload_sha256": payload_sha256,
            "train_py_bytes": len(script_bytes),
            "train_py_sha256": hashlib.sha256(script_bytes).hexdigest(),
            "metadata_sha256": _hash(metadata_path),
        }
        _atomic_json(stage / "plan.json", plan)
    return plan


def push_v16_job(
    stage_dir: str | Path,
    *,
    planned_cap_hours: float,
    reserve_hours: float = RESERVE_HOURS,
    phase: str = "explore",
    event: str = "push",
):
    """Idempotent push enforcing per-account reserve AND pre-confirmation Phase-4 floor."""
    if not math.isfinite(planned_cap_hours) or planned_cap_hours <= 0:
        raise ValueError("planned_cap_hours must be positive and finite")
    effective_reserve = max(float(reserve_hours), CONFIRM_QUOTA_RESERVE_PER_ACCOUNT_HOURS if phase == "explore" else RESERVE_HOURS)
    stage = Path(stage_dir).resolve()
    plan = json.loads((stage / "plan.json").read_text())
    account, slug = plan["account"], plan["slug"]
    kernel = v15._kernel_id(account, slug)
    marker = stage / f"launch_{slug}.json"
    with job_lock(f"launch__{account}"):
        for name, key in (("train.py", "train_py_sha256"), ("kernel-metadata.json", "metadata_sha256")):
            if _hash(stage / name) != plan[key]:
                raise RuntimeError(f"{name} drifted from immutable plan.json")
        metadata = json.loads((stage / "kernel-metadata.json").read_text())
        if metadata["id"] != kernel or metadata["is_private"] is not True or metadata.get("kernel_sources"):
            raise ValueError("Launch metadata must be private and have empty kernel_sources")
        if marker.exists():
            old = json.loads(marker.read_text())
            if old["status"] == "PUSH_ACCEPTED":
                return old
            raise RuntimeError(f"Launch already attempted for {kernel}. Inspect {marker}")
        quotas = verify_both_accounts_quota()
        quota = quotas[account]
        available = v15._available_hours(quota)
        other_account = "<KAGGLE_ACCOUNT_ALT>" if account == "<ACCOUNT_SLUG>" else "<ACCOUNT_SLUG>"
        other_avail = v15._available_hours(quotas[other_account])
        log_quota_snapshot(account, {
            **quota,
            "slug": slug,
            "phase": phase,
            "planned_cap_hours": planned_cap_hours,
            "effective_reserve_hours": effective_reserve,
            "available_hours_after_reservations": available,
            "other_account_available_hours": other_avail,
        }, event)
        if available - effective_reserve + 1e-9 < planned_cap_hours:
            raise RuntimeError(
                f"Quota guard refused {kernel}: {available:.3f} h available, "
                f"{planned_cap_hours:.3f} h planned, {effective_reserve:.3f} h reserve (phase={phase})"
            )
        if phase == "explore" and (available - planned_cap_hours + other_avail) + 1e-9 < CONFIRM_QUOTA_RESERVE_TOTAL_HOURS:
            raise RuntimeError(
                f"Total Phase-4 reserve guard refused {kernel}: combined post-run "
                f"{available - planned_cap_hours + other_avail:.2f} h < {CONFIRM_QUOTA_RESERVE_TOTAL_HOURS:.2f} h"
            )
        listed = run_uvx_kaggle(account, ["kernels", "list", "--mine", "--search", slug, "--csv"])
        if any(row and row[0].strip() == kernel for row in csv.reader(listed.stdout.splitlines())):
            raise FileExistsError(f"Remote Kaggle kernel already exists: {kernel}")
        request = {"status": "PUSH_REQUESTED", "account": account, "slug": slug, "phase": phase,
                   "planned_cap_hours": planned_cap_hours, "quota": quota}
        _atomic_json(marker, request)
        result = run_uvx_kaggle(account, ["kernels", "push", "-p", str(stage)], check=False)
        accepted = result.returncode == 0 and "successfully pushed" in result.stdout.lower()
        response = {**request, "status": "PUSH_ACCEPTED" if accepted else "PUSH_NOT_ACCEPTED",
                    "returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}
        _atomic_json(marker, response)
        if not accepted:
            if "maximum batch gpu session count" in (result.stdout + result.stderr).lower() and marker.is_file():
                marker.unlink()
            raise RuntimeError(f"Kaggle push failed for {kernel}: {result.stdout}\n{result.stderr}")
        return response


def download_and_verify_v16_outputs(account: str, slug: str, dest_dir: str | Path, *, include_wandb: bool = True, include_ckpts: bool = True):
    with _v16_scratch():
        return v15.download_and_verify_v15_outputs(
            account, slug, dest_dir, include_wandb=include_wandb, include_ckpts=include_ckpts,
        )
