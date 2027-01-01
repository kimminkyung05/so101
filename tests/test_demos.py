"""Oracle version 2, the rules for what may be imitated, and the frozen final scene list."""
import hashlib
import json
import os
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from plushbench.config import CONFIG, ROOT
from plushbench.demos import read_demos, select
from plushbench.env import PlushEnv
from plushbench.evaluate import evaluate, load_manifest, make_policy, rollout
from plushbench.metrics import rejudge
from plushbench.scene import inside


def seg(kind="retrieve", outcome="success", after_failure=False, start=0, end=10, seen=900):
    return {"kind": kind, "outcome": outcome, "after_failure": after_failure, "start": start, "end": end, "instruction": {"en": f"{kind} it"},
            "before": {"target_visibility": {"visible_px": seen}, "object_visible_px": seen}}


def episode(target, *segs, success=True):
    return {"scene_id": "L4_s1", "target": target, "success": success, "termination": "success" if success else "timeout", "sim_time": 1.0,
            "instruction": {"en": f"Pick up the {target}."}, "segments": list(segs)}


def test_failed_actions_of_a_successful_episode_are_not_imitated():
    lists = select([episode("clean", seg("clear"), seg()), episode("retried", seg("clear"), seg(outcome="missed_or_slipped"), seg(after_failure=True)),
                    episode("failed", seg("clear"), seg(outcome="episode_ended:timeout"), success=False), episode("hidden", seg("clear", seen=20), seg())])
    assert [i["id"].removeprefix("L4_s1_") for i in lists["training"]] == ["clean", "clean_seg0", "clean_seg1", "retried_seg0", "failed_seg0", "hidden_seg1"]
    assert [(i["id"].removeprefix("L4_s1_"), i["role"]) for i in lists["recovery"]] == [("retried_seg1", "failure"), ("retried_seg2", "recovery"), ("failed_seg1", "failure")]
    assert {i["id"].removeprefix("L4_s1_"): i["reasons"] for i in lists["excluded"]} == {
        "retried": ["contains_failed_segment"], "failed": ["episode_failed:timeout"], "hidden": ["target_not_visible_at_start"], "hidden_seg0": ["object_not_visible_at_start"]}


def test_subtask_items_get_their_own_frames(tmp_path):
    (tmp_path / "results.json").write_text(json.dumps({"complete": True, "config": {"control_hz": 20}}))
    base = {"episode": "e", "scene": "s", "instruction": "x"}
    (tmp_path / "training.json").write_text(json.dumps({"items": [{"id": "e", **base, "view": "task", "start": 0, "end": 20}, {"id": "e_seg1", **base, "view": "subtask", "start": 12, "end": 20}]}))
    np.savez(tmp_path / "e.npz", state=np.arange(20)[:, None] * np.ones(6), action=np.arange(20)[:, None] * np.ones(6))
    for cam in ("external", "wrist"):
        w = cv2.VideoWriter(str(tmp_path / f"e_{cam}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (64, 48))
        for k in range(20):
            w.write(np.full((48, 64, 3), 10 * k, np.uint8))
        w.release()
    (whole,), (part,) = list(read_demos(tmp_path)), list(read_demos(tmp_path, "subtask"))
    assert len(whole["action"]) == 20 and part["action"][0, 0] == 12
    shown = [f["external"].mean() / 10 for f in part["frames"]()]
    np.testing.assert_allclose(shown, np.arange(12, 20), atol=0.5)


def test_oracle_v2_moves_the_doll_on_top_first():
    m, env = load_manifest("val"), PlushEnv(render=False)
    try:
        policy = make_policy("oracle_v2", env)
        r, traj = rollout(env, policy, m["scenes"]["L3_s13000"], "blue_bear")          # orange_duck lies on it; version 1 fails here
        assert r["success"] and r["policy_kind"] == "oracle" and r["privileged_input"]
        first, last = r["segments"]
        assert (first["kind"], first["object"], first["outcome"], last["kind"], last["outcome"]) == ("clear", "orange_duck", "success", "retrieve", "success")
        assert inside(CONFIG["safe_area"], first["after"]["object_pos"]["orange_duck"])
        assert first["start"] == 0 and first["end"] == last["start"] and last["end"] == len(traj["action"])
    finally:
        env.close()


def test_decisions_do_not_depend_on_the_process():
    """Two dolls were equally in the way here, and the order of a Python set decided."""
    code = ("import sys; sys.path.insert(0, 'src')\n"
            "from plushbench.evaluate import *\n"
            "env = PlushEnv(render=False); p = make_policy('oracle_v2_no_lookahead', env)\n"
            "r, _ = rollout(env, p, load_manifest('train')['scenes']['L4_s4002'], 'white_duck')\n"
            "print([(s['kind'], s['object'], s['start'], s['outcome']) for s in r['segments']])")
    runs = [subprocess.Popen([sys.executable, "-c", code], cwd=ROOT, env={**os.environ, "PYTHONHASHSEED": str(seed)}, stdout=subprocess.PIPE, text=True) for seed in range(4)]
    outputs = {p.communicate()[0] for p in runs}
    assert len(outputs) == 1 and "retrieve" in outputs.pop()


def test_giving_up_is_a_failure_that_the_raw_log_confirms():
    m, env = load_manifest("train"), PlushEnv(render=False)
    try:
        r, traj = rollout(env, make_policy("oracle_v2_no_lookahead", env), m["scenes"]["L3_s3008"], "white_duck")
        assert not r["success"] and r["termination"] == "gave_up" and r["give_up_reason"] and r["segments"][-1]["kind"] == "give_up"
        assert rejudge(traj, "white_duck", CONFIG)["termination"] == "gave_up"
    finally:
        env.close()


def test_uploaded_demonstrations_are_used_instead_of_recording(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import pipeline
    calls, source = [], tmp_path / "pc" / "train"
    source.mkdir(parents=True)
    for f in ("verified", "training.json"):
        (source / f).touch()
    (tmp_path / "backup").mkdir()
    with tarfile.open(tmp_path / "backup" / "demos_train.tar", "w") as t:
        t.add(source, "train")

    def run(*cmd):
        calls.append(str(cmd[1]))
        cmd[-1].mkdir()                                      # convert.py writes this folder
    monkeypatch.setattr(pipeline, "run", run)
    dataset = tmp_path / "data" / "smolvla" / "train"
    a = SimpleNamespace(model="smolvla", smoke=False, demo_limit=None, workers=1)
    pipeline.make_data(a, {"data": tmp_path / "data", "backup": tmp_path / "backup"}, None, None, dataset, "train")
    assert dataset.exists() and len(calls) == 1 and "convert.py" in calls[0]


def test_final_scene_list_is_frozen_and_shares_no_scene():
    lists = {s: load_manifest(s) for s in ("train", "val", "test", "fresh")}
    seeds = [s["seed"] for m in lists.values() for s in m["scenes"].values()]
    assert len(seeds) == len(set(seeds))
    for file, sha in (("test.json", "b5345a4f416dee6e3ed25ef2a8a035876557603737b80a621c041493468e7d6e"),
                      ("pdf_real_setup_v2/test.json", "92293423d57495b3b4434826ef3a1e1ce5ffcca764d469d711b38ca038d16e62")):
        assert hashlib.sha256((ROOT / "configs/scenes" / file).read_text(encoding="utf-8").encode()).hexdigest() == sha


def test_a_stopped_recording_goes_on_without_losing_finished_episodes(tmp_path):
    old, new, stem = tmp_path / "old", tmp_path / "new", "L1_s1000_red_bear"

    def record(out, *reuse):
        return evaluate("oracle_v2", "train", out, 1, "all", 1, reuse=(out, *reuse))[0]

    def files(folder):
        return {f.name: f.read_bytes() for f in folder.glob(f"{stem}*") if f.suffix != ".json"}

    assert record(old)["recording"] == "generated"
    before = files(old)
    assert record(old)["recording"] == "reused"
    (old / f"{stem}.json").unlink()                          # as recorded before results were stored per episode
    r = record(new, old)
    assert r["recording"] == "reused" and r["success"] and r["segments"] and files(new) == before == files(old)

    (new / f"{stem}.npz").write_bytes(before[f"{stem}.npz"][:500])          # stopped while writing
    assert record(new)["recording"] == "generated" and not list(new.glob("replaced_*"))

    with np.load(new / f"{stem}.npz") as d:                  # complete, but another controller made it
        np.savez(new / f"{stem}.npz", **{**d, "action": d["action"] + 0.01})
    (new / f"{stem}.json").unlink()
    assert record(new)["recording"] == "generated" and len(list(new.glob("replaced_*/*"))) == 3
