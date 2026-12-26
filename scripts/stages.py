"""Staged check of every model, one folder of logs per model, one status table.

A  install the environment and import the model code
B  convert the common demonstrations and read a batch through the official loader
C  load the real official weights, one observation, no simulator
D  CONNECTION CHECK: 3 s closed loop in the common MuJoCo environment, with the checkpoint of stage E. Never a task result
E  fine-tuning smoke test (2 steps) with the official training script
R  only on request (--stages R), OpenVLA and OFT: kill training, delete the run folder, resume from the backup (scripts/check_resume.py)

python scripts/stages.py --run-id today --device cuda            real weights (needs an NVIDIA GPU, or enough RAM with --device cpu)
python scripts/stages.py --run-id today --device cpu --tiny      stages E and D with a random small network, logged under dummy/

results/<run id>/<model>/{real,dummy}/<stage>.json  command, settings, exit code, seconds, GPU memory, error text
                                       <stage>.log   everything the command printed
                                       packages_<sha>.txt  every installed package of the model environment (the json names the file)
                                       attempts/     earlier runs of the same stage
results/<run id>/status.md             one table. A stage that did not run has no log and no numbers.
No stage says anything about task success: success rates come only from evaluation episodes with the full time limit.
"""
import argparse
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
import tomllib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from pipeline import packages, python
from plushbench.checkpoints import checkpoints, info, model_dir
from plushbench.runtime import runtime_info

NO_TINY = ("smolvla",)                                     # small enough to run with its real weights
MODELS = ("smolvla", "pi05", "openvla", "openvla_oft")
ORDER = "ABCED"                                             # D uses the checkpoint of E
RESUMABLE = ("openvla", "openvla_oft")                      # they share plushbench.resume
TITLES = {"R": "강제 종료 후 재개", "A": "설치·import", "B": "데이터 변환·형식", "C": "실제 가중치·단일 추론", "E": "미세조정 smoke", "D": "연결 검증 (3초 폐루프)"}
KO = {"succeeded": "실행 성공", "failed": "실행 실패", "not_run": "미실행"}
COMMON = python(ROOT / ".venv")


def ram_gb() -> float:
    if os.name == "nt":
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), *((n, ctypes.c_ulonglong) for n in "abcdefg")]

        s = Status(length=ctypes.sizeof(Status))
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        return s.a / 2**30
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30


def gpu() -> dict | None:
    if not shutil.which("nvidia-smi"):
        return None
    out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    if not out.strip():
        return None
    name, total, used, driver = out.splitlines()[0].split(", ")
    return {"name": name, "total_mb": int(total), "used_mb": int(used), "driver": driver}


def weights_source(w: dict) -> dict:
    """Where the base weights come from, exactly enough to get the same files again."""
    if "repo" in w:
        cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
        also = {r: f.read_text().strip() if (f := cache / f"models--{r.replace('/', '--')}" / "refs/main").exists() else None for r in w.get("also", [])}
        return {"source": f"https://huggingface.co/{w['repo']}", "revision": w["revision"], **({"also_loaded_by_the_library": also} if also else {})}
    bucket, prefix = w["checkpoint"].removeprefix("gs://").split("/", 1)
    url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o?prefix={prefix}/&fields=items(name,crc32c)&maxResults=1000"
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            found = hashlib.sha256("\n".join(sorted(f"{i['name']} {i['crc32c']}" for i in json.load(r)["items"])).encode()).hexdigest()
    except (OSError, ValueError, KeyError) as e:
        found = f"could not be read: {e}"
    return {"source": w["checkpoint"], "revision": found, "same_as_model_toml": found == w["revision"]}


def execute(commands: list[list], log: Path, timeout: float) -> dict:
    """Runs the commands one after another; stops at the first failure."""
    log.parent.mkdir(parents=True, exist_ok=True)
    before, peak, stop, code = gpu(), [0], threading.Event(), 0

    def watch():
        while not stop.wait(1):
            peak[0] = max(peak[0], gpu()["used_mb"])

    if before:
        threading.Thread(target=watch, daemon=True).start()
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as f:
        for c in commands:
            f.write(f"$ {subprocess.list2cmdline(map(str, c))}\n")
            f.flush()
            p = subprocess.Popen([str(x) for x in c], stdout=f, stderr=subprocess.STDOUT, cwd=ROOT, env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"})
            try:
                code = p.wait(max(1, timeout - (time.time() - t0)))
            except subprocess.TimeoutExpired:
                kill_tree(p)
                f.write(f"\nstopped after the time limit of {timeout:.0f} s\n")
                code = "timeout"
            if code != 0:
                break
    stop.set()
    text = log.read_text(encoding="utf-8", errors="replace")
    return {"status": "succeeded" if code == 0 else "failed", "exit_code": code, "seconds": round(time.time() - t0, 1),
            "gpu": {**{k: before[k] for k in ("name", "total_mb", "driver")}, "used_before_mb": before["used_mb"], "peak_mb": peak[0]} if before else None,
            "error": None if code == 0 else text[-4000:]}


def details(stage: str, model: str, a, cfg: dict, paths: dict, out: Path) -> dict:
    """What is needed to repeat the stage: code, packages, weights, and the settings the official training script really used."""
    run, installed = paths["runs"] / model / f"stage_{a.run_id}{'_dummy' if a.tiny else ''}", packages(ROOT / "models" / model / ".venv")
    file = out / f"packages_{hashlib.sha256(installed.encode()).hexdigest()[:8]}.txt"
    file.write_text(installed, encoding="utf-8")
    d = {"source_code": cfg.get("source"), "runtime": runtime_info(), "packages": file.name}
    if stage in "CEDR" and not a.tiny:
        d["base_weights"] = weights_source(cfg["weights"])
    done = checkpoints(run / "checkpoints")
    if stage in "ED" and done:
        d["checkpoint"] = {"path": str(model_dir(done[-1])), **info(str(model_dir(done[-1])))}
    if stage == "E":
        for f in (run / "official_config.json", run / "official_config.txt", *(c / "pretrained_model/train_config.json" for c in done[-1:])):
            if f.exists():
                shutil.copy(f, out / f"E_{f.name}")
        if (run / "gpu_memory.json").exists():
            d["gpu_memory"] = json.loads((run / "gpu_memory.json").read_text(encoding="utf-8"))
    if stage == "R" and (out / "R_resume.json").exists():
        d["resume"] = json.loads((out / "R_resume.json").read_text(encoding="utf-8"))
    return d


def kill_tree(p: subprocess.Popen) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
    p.kill()
    p.wait()


def blocked(stage: str, cfg: dict, device: str, tiny: bool) -> str | None:
    """Why this stage cannot run here; checked before starting, so nothing is written as if it had run."""
    if stage == "R" and cfg["name"] not in RESUMABLE:
        return "이 단계는 OpenVLA와 OFT만 지원"
    if stage in "AB" or tiny:
        return None
    if device == "cuda":
        return None if gpu() else "NVIDIA GPU가 없음"
    return None if ram_gb() >= cfg["real_ram_gb"] else f"실제 가중치를 CPU로 열려면 RAM 약 {cfg['real_ram_gb']}GB 필요, 이 PC는 {ram_gb():.0f}GB (GPU도 없음)"


def commands(stage: str, model: str, a, cfg: dict, paths: dict, out: Path) -> list[list]:
    folder = ROOT / "models" / model
    py = python(folder / ".venv")
    dataset = paths["data"] / model / "smoke"
    run = paths["runs"] / model / f"stage_{a.run_id}{'_dummy' if a.tiny else ''}"
    pipeline = [sys.executable, "scripts/pipeline.py", "--model", model, "--paths", a.paths, "--smoke", "--device", a.device]
    if stage == "A":
        imports = "import sys, importlib; sys.path[:0] = ['.repo', '../../src']; [print('import', m, getattr(importlib.import_module(m), '__version__', '')) for m in " + repr(cfg["imports"]) + "]"
        return [[*pipeline, "--stage", "setup"], [py, "-c", f"import os; os.chdir({str(folder)!r}); {imports}"]]
    if stage == "B":
        shutil.rmtree(dataset, ignore_errors=True)          # the small smoke copy only: always convert again
        return [[*pipeline, "--stage", "data"], [py, folder / "convert.py", "--check", dataset]]
    if stage == "C":
        obs = out / "observation.npz"
        return [[COMMON, "scripts/observation.py", obs], [py, folder / "server.py", "--checkpoint", "base", "--device", a.device, "--once", obs, "--out", out / "C_inference.json"]]
    tiny = ["--tiny"] if a.tiny else []
    if stage == "R":
        return [[COMMON, "scripts/check_resume.py", "--model", model, "--data", dataset, "--work", run.with_name(run.name + "_resume"),
                 "--out", out / "R_resume.json", "--device", a.device, *tiny]]
    if stage == "E":
        shutil.rmtree(run, ignore_errors=True)              # this run id only: a smoke test always trains
        return [[py, folder / "train.py", "--data", dataset, "--run", run, "--smoke", "--device", a.device, *tiny]]
    found = checkpoints(run / "checkpoints")
    return [[*pipeline, "--stage", "eval", *tiny, "--checkpoint", model_dir(found[-1]), "--out", out / "D_rollout"]] if found else []


def measured(records: dict) -> list[str]:
    rows = []
    for m in MODELS:
        c, e, d = (records.get((m, s), {}) for s in "CED")
        if not (c.get("inference") or e.get("exit_code") is not None):
            continue
        gpu_, first, later = next((r["gpu"] for r in (c, e, d) if r.get("gpu")), None), "-", "-"
        if c.get("inference"):
            first, *rest = c["inference"]["inference_s"]
            first, later = f"{first:.3f}초", f"{statistics.median(rest):.3f}초"
        calls = [x["model_s"] for x in d.get("inference_calls", [])][1:]
        device = f"{gpu_['name']} ({gpu_['total_mb'] / 1024:.0f}GB)" if gpu_ else "CPU"
        memory = " / ".join(f"{r['gpu']['peak_mb'] / 1024:.1f}GB" if r.get("gpu") else "-" for r in (c, e, d))
        rows.append(f"| {m} | {device} | {first} / {later} | {f'{statistics.median(calls):.3f}초' if calls else '-'} | {memory} |")
    return ["### 측정값", "", "| 모델 | 장치 | C 첫 추론 / 이후 중앙값 | D 추론 중앙값 (첫 요청 제외) | GPU 메모리 최댓값 C / E / D |", "|---|---|---|---|---|", *rows, "",
            "GPU 메모리는 `nvidia-smi`로 1초마다 읽은 GPU 전체 사용량입니다. 프로세스가 직접 잰 값은 C와 E의 json(`gpu_memory`)에 있습니다.", ""] if rows else []


def table(folder: Path) -> str:
    lines = [f"# 단계별 검증 상태: {folder.name}", "", "설치·추론·학습 smoke의 성공은 태스크 성공이 아닙니다. D는 모델과 시뮬레이터의 **연결 검증**입니다. 제한 시간을 3초로 줄인 실행이라 유효한 평가 에피소드가 아니며, 그래서 Task SR이 없습니다.", ""]
    commits = sorted({r["runtime"]["commit"] + (" + 커밋하지 않은 변경" if r["runtime"]["uncommitted_changes"] else "")
                      for f in folder.glob("*/*/?.json") if "runtime" in (r := json.loads(f.read_text(encoding="utf-8")))})
    lines += [f"실행한 코드의 commit: {', '.join(commits)}", ""] if commits else []
    for kind, title in (("real", "실제 모델"), ("dummy", "더미: 작은 무작위 신경망으로 코드 경로만 확인")):
        records = {(m, s): json.loads(f.read_text(encoding="utf-8")) for m in MODELS for s in ORDER + "R" if (f := folder / m / kind / f"{s}.json").exists()}
        if not records:
            continue
        stages = [s for s in ORDER if kind == "real" or s in "ED"] + ["R"] * any(s == "R" for _, s in records)
        lines += [f"## {title}", "", "| 모델 | 구현 | " + " | ".join(f"{s} {TITLES[s]}" for s in stages) + " |", "|---" * (len(stages) + 2) + "|"]
        for m in [m for m in MODELS if kind == "real" or m not in NO_TINY]:
            cells = []
            for s in stages:
                r = records.get((m, s))
                cells.append("미실행" if r is None else KO[r["status"]] + (f" ({r['seconds']:.0f}초)" if r["status"] != "not_run" else f": {r['reason']}"))
            done = all((ROOT / "models" / m / f).exists() for f in ("requirements.txt", "convert.py", "train.py", "server.py"))
            lines.append(f"| {m} | {'완료' if done else '미완료'} | " + " | ".join(cells) + " |")
        lines.append("")
        if kind == "real":
            lines += measured(records)
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--stages", default=ORDER, help="any of A B C D E, for example ABC; R only when named")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--paths", type=Path, default=ROOT / "configs/paths/local.toml")
    ap.add_argument("--timeout", type=float, default=3600, help="seconds per stage")
    a = ap.parse_args()
    paths = {k: (ROOT / v if v else None) for k, v in tomllib.loads(a.paths.read_text(encoding="utf-8")).items()}
    os.environ["PLUSHBENCH_WEIGHTS"] = str(paths["weights"])
    base = paths["results"] / a.run_id
    for model in [m for m in a.models if not (a.tiny and m in NO_TINY)]:      # one after another: they share one GPU
        cfg = {"name": model, **tomllib.loads((ROOT / "models" / model / "model.toml").read_text(encoding="utf-8"))}
        for stage in [s for s in ORDER + "R" if s in a.stages and (not a.tiny or s in "EDR")]:
            out = base / model / ("dummy" if a.tiny else "real")
            record = {"model": model, "stage": stage, "weights": "none" if stage in "AB" else "tiny_random" if a.tiny else "official", "device": a.device,
                      "purpose": {"D": "connection_check", "E": "smoke_test", "R": "resume_check"}.get(stage, "installation_and_loading"),
                      "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "settings": cfg}
            for old in (out / f"{stage}.log", out / f"{stage}.json", *out.glob(f"{stage}_*")):       # earlier attempts are kept, failures included
                if old.exists():
                    (out / "attempts").mkdir(exist_ok=True)
                    old.rename(out / "attempts" / f"{old.stem}_{time.strftime('%H%M%S', time.localtime(old.stat().st_mtime))}{old.suffix}")
            reason = blocked(stage, cfg, a.device, a.tiny)
            cmds = [] if reason else commands(stage, model, a, cfg, paths, out)
            if not cmds:
                record |= {"status": "not_run", "reason": reason or "E단계의 체크포인트가 없음"}
            else:
                out.mkdir(parents=True, exist_ok=True)
                record |= {"commands": [subprocess.list2cmdline(map(str, c)) for c in cmds], **execute(cmds, out / f"{stage}.log", a.timeout)}
                record |= details(stage, model, a, cfg, paths, out)
                if stage == "A" and (f := ROOT / "models" / model / ".venv/unchanged_environments.txt").exists():      # compared by pipeline.py at the installation
                    record["environments_unchanged_by_this_installation"] = f.read_text(encoding="utf-8").split()
                if stage == "C" and (out / "C_inference.json").exists():
                    record["inference"] = json.loads((out / "C_inference.json").read_text(encoding="utf-8"))
                if stage == "D" and (out / "D_rollout" / "results.json").exists():
                    if episodes := json.loads((out / "D_rollout" / "results.json").read_text(encoding="utf-8"))["results"]:
                        record |= {"inference_calls": episodes[0]["inference"], "simulated_seconds": episodes[0]["sim_time"], "valid_evaluation_episodes": 0, "task_sr": None,
                                   "task_sr_null_reason": "connection check with a 3 s time limit: not an evaluation episode"}
            out.mkdir(parents=True, exist_ok=True)
            (out / f"{stage}.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
            (base / "status.md").write_text(table(base), encoding="utf-8")
            print(f"{model} {'dummy ' if a.tiny else ''}{stage}: {record['status']} {record.get('seconds', record.get('reason'))}", flush=True)
    print((base / "status.md").read_text(encoding="utf-8"))
