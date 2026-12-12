"""Offline experiment tracking and coordinator records for V16."""
from __future__ import annotations

import csv
import fcntl
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from src.v14.tracking import (
    collect_provenance_and_hardware,
    count_model_params,
    log_end_of_run_diagnostics,
    log_epoch_metrics,
    log_gpu_memory_metrics,
    log_step_metrics,
)

from .config import (
    DEFAULT_WANDB_ENTITY,
    DEFAULT_WANDB_PROJECT,
    V16_EXPERIMENTS_DIR,
    V16_LEDGER_COLUMNS,
    V16_LEDGER_PATH,
    V16_QUOTA_LOG_PATH,
    V16_RUNS_DIR,
)


def _check_exp_id(exp_id: str) -> None:
    if Path(exp_id).name != exp_id or exp_id in {"", ".", ".."}:
        raise ValueError(f"Expected a single experiment ID, got {exp_id!r}")


def default_v16_wandb_dir(exp_id: str) -> str:
    _check_exp_id(exp_id)
    if Path("/kaggle/working").exists():
        return "/kaggle/working"
    return str((V16_EXPERIMENTS_DIR / exp_id).resolve())


def init_v16_wandb(
    *,
    exp_id: str,
    run_name: str,
    group: str,
    job_type: str,
    config: dict[str, Any],
    parent_exp_id: str | None = None,
    fold: int | None = None,
    kaggle_job_id: str | None = None,
    tags: list[str] | None = None,
    notes: str = "",
    wandb_dir: str | None = None,
    model: Any | None = None,
    enabled: bool = True,
):
    if not enabled:
        return None
    _check_exp_id(exp_id)
    resolved_dir = Path(wandb_dir or default_v16_wandb_dir(exp_id)).resolve()
    resolved_dir.mkdir(parents=True, exist_ok=True)
    os.environ["WANDB_MODE"] = "offline"
    os.environ["WANDB_DIR"] = str(resolved_dir)
    import wandb

    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)
    full_config = {
        **collect_provenance_and_hardware(),
        **config,
        "exp_id": exp_id,
        "config_sha256": hashlib.sha256(canonical.encode()).hexdigest(),
        "parent_exp_id": parent_exp_id,
        "fold": fold,
        "kaggle_job_id": kaggle_job_id,
    }
    if model is not None:
        full_config.update(count_model_params(model))
    return wandb.init(
        project=DEFAULT_WANDB_PROJECT,
        entity=DEFAULT_WANDB_ENTITY,
        name=run_name,
        group=group,
        job_type=job_type,
        tags=list(tags or []),
        notes=notes,
        config=full_config,
        dir=str(resolved_dir),
        mode="offline",
        reinit="create_new",
    )


def log_exposure_metrics(run, epoch: int, exposure_dict: dict[str, Any]) -> None:
    if run is None:
        return

    def flatten(prefix: str, values: dict[str, Any]):
        for key, value in values.items():
            path = f"{prefix}/{key}"
            if isinstance(value, dict):
                yield from flatten(path, value)
            elif isinstance(value, (int, float)):
                yield path, float(value)

    run.log({"epoch": epoch, **dict(flatten("exposure", exposure_dict))})


def finish_v16_wandb(run, summary: dict[str, Any]) -> None:
    """Log diagnostics, finish W&B, and materialize config.yaml + wandb-summary.json for offline parity."""
    if run is None:
        return
    run_dir = Path(run.dir)
    try:
        try:
            config_dict = dict(run.config.as_dict())
        except Exception:
            config_dict = {}
        try:
            log_end_of_run_diagnostics(run, summary_dict=summary)
        finally:
            run.finish()
    except Exception:
        try:
            run.finish()
        except Exception:
            pass
        return

    files_dir = run_dir if run_dir.name == "files" else (run_dir / "files")
    files_dir.mkdir(parents=True, exist_ok=True)
    config_path = files_dir / "config.yaml"
    if not config_path.is_file():
        import yaml

        safe_cfg = json.loads(json.dumps(config_dict, default=str))
        _write_atomic(config_path, yaml.safe_dump({k: {"value": v} for k, v in safe_cfg.items()}, sort_keys=False))
    summary_path = files_dir / "wandb-summary.json"
    if not summary_path.is_file():
        safe_sum = json.loads(json.dumps(summary, default=str))
        _write_atomic(summary_path, json.dumps(safe_sum, indent=2, sort_keys=True) + "\n")


def _write_atomic(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as output:
        tmp = Path(output.name)
        try:
            output.write(content)
            output.flush()
            os.fsync(output.fileno())
            tmp.replace(path)
        finally:
            if tmp.exists():
                tmp.unlink()
    return path


def write_run_record(exp_id: str, payload: dict[str, Any]) -> Path:
    _check_exp_id(exp_id)
    return _write_atomic(V16_RUNS_DIR / f"{exp_id}.json", json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")


def append_v16_ledger(row_dict: dict[str, Any], tsv_path: str | Path = V16_LEDGER_PATH) -> Path:
    path = Path(tsv_path)
    extra = row_dict.keys() - set(V16_LEDGER_COLUMNS)
    if extra:
        raise ValueError(f"Unrecognized V16 ledger columns: {sorted(extra)}")
    if not row_dict.get("exp_id"):
        raise ValueError("Ledger row must include exp_id")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", newline="", encoding="utf-8") as output:
        fcntl.flock(output, fcntl.LOCK_EX)
        output.seek(0)
        header = next(csv.reader(output, delimiter="\t"), None)
        if header is not None and header != V16_LEDGER_COLUMNS:
            raise ValueError(f"Unexpected V16 ledger header in {path}")
        output.seek(0, os.SEEK_END)
        writer = csv.DictWriter(output, fieldnames=V16_LEDGER_COLUMNS, delimiter="\t", lineterminator="\n")
        if header is None:
            writer.writeheader()
        writer.writerow(row_dict)
    return path


def log_quota_snapshot(account: str, info: dict[str, Any], event: str, log_path: str | Path = V16_QUOTA_LOG_PATH) -> Path:
    path = Path(log_path)
    entry = {"timestamp": datetime.now(timezone.utc).isoformat(), "account": account, "event": event, "info": info}
    line = json.dumps(entry, sort_keys=True, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as output:
        fcntl.flock(output, fcntl.LOCK_EX)
        output.write(line)
    return path
