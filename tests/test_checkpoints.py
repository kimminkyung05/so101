"""Losing a session must never lose or corrupt the newest complete checkpoint. Shared by all models."""
from plushbench.checkpoints import checkpoints, info, keep_and_backup, mark, model_dir, restore


def save(folder, step, complete=True):
    d = folder / str(step)
    d.mkdir(parents=True)
    (d / "weights").write_text(str(step))
    if complete:
        mark(d, "finetuned_smoke")


def test_newest_complete_checkpoints_are_kept_and_restored(tmp_path):
    ck, backup = tmp_path / "ck", tmp_path / "drive"
    for step in (999, 1999, 10999):                        # openpi does not pad: 10999 must sort after 1999
        save(ck, step)
        keep_and_backup(ck, backup)
    save(ck, 11999, complete=False)                        # interrupted while saving
    keep_and_backup(ck, backup)
    assert [p.name for p in checkpoints(backup)] == [p.name for p in checkpoints(ck)] == ["1999", "10999"]
    restore(tmp_path / "new", backup)
    newest = checkpoints(tmp_path / "new")[-1]
    assert (newest / "weights").read_text() == "10999" and info(model_dir(newest)) == {"weights": "finetuned_smoke", "steps": 10999}


def test_half_copied_backup_is_replaced(tmp_path):
    ck, backup = tmp_path / "ck", tmp_path / "drive"
    save(ck, 1000)
    save(backup, 1000, complete=False)
    (backup / ".partial").mkdir()
    keep_and_backup(ck, backup)
    assert [p.name for p in checkpoints(backup)] == ["1000"] and not (backup / ".partial").exists()


def test_few_backups_and_a_small_final_one(tmp_path):
    ck, backup, stored = tmp_path / "ck", tmp_path / "drive", []
    for step in range(1000, 30000, 1000):
        save(ck, step)
        (ck / str(step) / "train_state").mkdir()
        keep_and_backup(ck, backup, keep=1, every=10_000, last=29_000, resume_only=("train_state",))
        stored.append([(p.name, (p / "train_state").exists()) for p in checkpoints(backup)])
    assert [s for i, s in enumerate(stored) if i == 0 or s != stored[i - 1]] == [[], [("10000", True)], [("20000", True)], [("29000", False)]]


def test_no_backup_without_space(tmp_path, monkeypatch, capsys):
    ck, backup = tmp_path / "ck", tmp_path / "drive"
    save(ck, 1000)
    monkeypatch.setattr("shutil.disk_usage", lambda p: type("Usage", (), {"free": 0}))
    for _ in range(2):
        keep_and_backup(ck, backup)
    assert not checkpoints(backup) and len(checkpoints(ck)) == 1 and capsys.readouterr().out.count("NO BACKUP") == 1
