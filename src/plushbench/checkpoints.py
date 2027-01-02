"""Checkpoint folders of every model: <run>/checkpoints/<step>/ holds a file `complete` once it is fully written.
Standard library only, Python >= 3.10."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

INFO = "plushbench.json"                                    # {"weights": kind, "steps": n}, read by the model server


def checkpoints(folder: Path) -> list[Path]:
    """Complete checkpoints, oldest first."""
    return sorted((p for p in folder.glob("[0-9]*") if (p / "complete").exists()), key=lambda p: int(p.name)) if folder.exists() else []


def model_dir(checkpoint: Path) -> Path:
    """What a server gets as --checkpoint."""
    inner = checkpoint / "pretrained_model"
    return inner if inner.exists() else checkpoint


def mark(checkpoint: Path, kind: str) -> None:
    """kind: finetuned (main training, maybe still running: see steps) | finetuned_smoke (a few steps) | tiny_random (random network)."""
    if not (checkpoint / "complete").exists():
        (model_dir(checkpoint) / INFO).write_text(json.dumps({"weights": kind, "steps": int(checkpoint.name)}), encoding="utf-8")
        (checkpoint / "complete").touch()


def info(checkpoint: str) -> dict:
    f = Path(checkpoint) / INFO
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"weights": "unknown", "steps": None}


def _due(newest: Path, backup: Path, every: int, final: bool) -> bool:
    stored = checkpoints(backup)
    return not (backup / newest.name / "complete").exists() and (final or int(newest.name) - (int(stored[-1].name) if stored else 0) >= every)


def _fits(newest: Path, backup: Path, leave_out: tuple) -> bool:
    """A full Google Drive accepts files without an error and never uploads them."""
    size = sum(f.stat().st_size for f in newest.rglob("*") if f.is_file() and f.relative_to(newest).parts[0] not in leave_out)
    free = shutil.disk_usage(backup).free
    if free < size and newest not in _warned:
        _warned.add(newest)
        print(f"WARNING: NO BACKUP of step {newest.name}: it needs {size / 1e9:.1f} GB, {free / 1e9:.1f} GB are free in {backup}. It exists only in {newest}", flush=True)
    return free >= size


_warned = set()                                            # the training scripts ask again every few seconds


def keep_and_backup(folder: Path, backup: Path | None, keep: int = 2, every: int = 1, last: int | None = None, resume_only: tuple = ()) -> None:
    """Copy the newest complete checkpoint to `backup` (never half a one) and drop old ones on both sides.
    every: steps between two backups, because Drive keeps deleted ones in its trash, which counts as used space.
    last: the final step, always copied, without the `resume_only` folders."""
    done = checkpoints(folder)
    final = bool(done) and last is not None and int(done[-1].name) >= last
    leave_out = resume_only if final else ()
    if backup and done and _due(done[-1], backup, every, final):
        backup.mkdir(parents=True, exist_ok=True)
        tmp = backup / ".partial"
        shutil.rmtree(tmp, ignore_errors=True)
        if _fits(done[-1], backup, leave_out):
            shutil.copytree(done[-1], tmp, ignore=lambda d, names: [n for n in names if Path(d) == done[-1] and n in leave_out])
            shutil.rmtree(backup / done[-1].name, ignore_errors=True)
            tmp.rename(backup / done[-1].name)
            for old in checkpoints(backup)[:-keep]:
                shutil.rmtree(old)
    for old in done[:-keep]:
        shutil.rmtree(old)


def restore(folder: Path, backup: Path | None) -> None:
    """New session: bring the newest backed-up checkpoint back when there is none here."""
    if backup and not checkpoints(folder) and checkpoints(backup):
        newest = checkpoints(backup)[-1]
        tmp = folder / ".partial"                            # `complete` could be copied before the large files
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(newest, tmp)
        shutil.rmtree(folder / newest.name, ignore_errors=True)
        tmp.rename(folder / newest.name)
