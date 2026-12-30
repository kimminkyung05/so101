"""Metrics from the raw logs of a run. Definitions and sources: docs/metrics.md.

Everything here is computed from results.json and the npz files, so it can be recomputed without the simulator.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from plushbench.env import Judge

SCHEMA_VERSION = 3                                          # results.json + npz layout, see docs/metrics.md
SIGNALS = ("object_pos", "object_speed", "jaw_contact", "gripper_command")
OCCLUSION = ("none", "light", "medium", "heavy", "unmeasured")
# What was evaluated. Shown beside every success rate; it never decides whether there is one.
KINDS = {"pretrained_base": "official weights without any fine-tuning on this task",
         "finetuned_smoke": "official weights after a few smoke-test steps: NOT the main fine-tuning",
         "finetuned": "main fine-tuning", "tiny_random": "small random network: NOT a VLA model",
         "dummy": "dummy policy: NOT a VLA model", "oracle": "reads exact poses: NOT comparable with sensor-based policies",
         "unknown": "checkpoint without a record of its training"}


def scene_type(r: dict) -> str:
    """One doll, or several: every scene with more than one doll counts as a cluster."""
    return "single" if r["level"] == 1 else "cluster"


def occlusion_level(external: dict, bounds: dict) -> str:
    """Severity of S = 1 - visibility in the external camera. Bounds come from the train list, never from results."""
    if external["status"] != "ok":
        return "unmeasured"
    s = 1 - external["visibility"]
    return "none" if s <= 0 else "light" if s <= bounds["q1"] else "medium" if s <= bounds["q3"] else "heavy"


def rejudge(log, target: str, cfg: dict) -> dict:
    """Judge a logged episode again, with the same code that judged it live."""
    rows = [dict(zip(SIGNALS, r)) for r in zip(*(log[k] for k in SIGNALS), strict=True)]
    judge, reason = Judge([str(n) for n in log["object_names"]], target, rows[0], cfg), None
    for row in rows[1:]:
        if reason := judge.update(row):
            break
    if reason is None:
        reason = next((k for k in ("model_error", "gave_up") if k in log), None)      # ended by the policy, not by the judge
    if reason is None and len(log["action"]) == len(rows) and not np.isfinite(log["action"][-1]).all():
        reason = "control_failure"
    return {**judge.report(reason or "running"), "sim_time": round(judge.steps / cfg["control_hz"], 3)}


def _rate(rows: list[dict]) -> dict:
    k = sum(r["success"] for r in rows)
    return {"successes": k, "episodes": len(rows), "rate": round(k / len(rows), 4) if rows else None}


def grasping_sr(results: list[dict], target_only: bool) -> dict:
    """Mean over episodes of successful / attempted grasps. Episodes without an attempt have no ratio and are counted."""
    per_episode = []
    for r in results:
        tries = [g for g in r["manipulation"]["grasp_attempts"] if not target_only or g["object"] == r["target"]]
        per_episode.append((sum(g["success"] for g in tries), len(tries)))
    ratios = [s / n for s, n in per_episode if n]
    s, n = (sum(x) for x in zip(*per_episode)) if per_episode else (0, 0)
    return {"value": round(float(np.mean(ratios)), 4) if ratios else None, "episodes_with_attempts": len(ratios),
            "episodes_without_attempts": len(per_episode) - len(ratios), "pooled": {"successes": s, "attempts": n, "rate": round(s / n, 4) if n else None}}


def _unsupported(reason: str) -> dict:
    return {"supported": False, "value": None, "reason": reason}


def compute(record: dict) -> dict:
    results = record["results"]
    calls = [c for r in results for c in r["inference"]]
    kinds = sorted({r["policy_kind"] for r in results})
    # Valid episodes ran under the full common budget until the judge ended them. How the policy was trained plays no part.
    invalid = ("no evaluation episode: the only run was a connection check with a shortened time limit" if record["purpose"] != "evaluation"
               else "run is incomplete (infrastructure error)" if not record["complete"] else "no episode was executed" if not results else None)
    in_split = record.get("episodes_in_split", len(results))

    def median_ms(key):
        v = [c[key] for c in calls if c[key] is not None]
        return round(1000 * float(np.median(v)), 1) if v else None

    if invalid:
        sr, grasp = {"all": None, "scene": None, "occlusion": None}, _unsupported(invalid)
    else:
        sr = {"all": _rate(results),
              "scene": {k: _rate([r for r in results if scene_type(r) == k]) for k in ("single", "cluster")},
              "occlusion": {k: _rate([r for r in results if r["occlusion"] == k]) for k in OCCLUSION}}
        grasp = ({"supported": True, "all_dolls": grasping_sr(results, False), "target_doll": grasping_sr(results, True)}
                 if record["config"]["grasp_events"]["validated"] else _unsupported("grasp event detection is not validated yet"))
    no_push = _unsupported(invalid or "no push detector: grasp + push cannot be counted")
    return {"valid_evaluation": invalid is None, "invalid_reason": invalid, "policy_kind": kinds,
            "trained_steps": sorted({(r.get("settings") or {}).get("trained_steps") or 0 for r in results}),
            "episodes": {"valid": 0 if invalid else len(results), "executed": len(results), "in_split": in_split, "full_list": len(results) == in_split}, "task_sr": sr, "grasping_sr": grasp,
            "action_steps": no_push, "retrieval_action_steps": {**no_push, "successful_episodes": None if invalid else sr["all"]["successes"]},
            "diagnostics": {"wrong_object_delivered": sum(r["termination"] == "wrong_object_delivered" for r in results),
                            "target_dropped": sum(r["target_dropped"] for r in results),
                            **{k: sum(r["termination"] == k for r in results) for k in ("timeout", "model_error", "control_failure", "gave_up")}},
            "time": {"wall_s_total": round(sum(r["wall_time"] for r in results), 1),
                     "sim_s_total": round(sum(r["sim_time"] for r in results), 1),
                     "inference_requests": len(calls), "inference_round_trip_ms_median": median_ms("round_trip_s"),
                     "inference_model_ms_median": median_ms("model_s")}}


def summarize(record: dict) -> str:
    results, m = record["results"], compute(record)
    sr, t = m["task_sr"], m["time"]
    steps = "".join(f", {n} training steps" for n in m["trained_steps"] if n)
    lines = [*(f"Policy type: `{k}`{steps} ({KINDS[k]})." for k in m["policy_kind"]), "", "## Task Success Rate (primary)", ""]
    if m["valid_evaluation"] and not m["episodes"]["full_list"]:
        lines += [f"Partial list: {len(results)} of {m['episodes']['in_split']} episodes. Do not compare with a full evaluation.", ""]
    if m["valid_evaluation"]:
        groups = [("all", sr["all"]), *sr["scene"].items(), *((f"occlusion {k}", v) for k, v in sr["occlusion"].items())]
        lines += ["| episodes | successes / episodes | Task SR |", "|---|---|---|"]
        lines += [f"| {name} | {v['successes']}/{v['episodes']} | {'-' if v['rate'] is None else format(v['rate'], '.1%')} |" for name, v in groups]
    else:
        lines += [f"null: {m['invalid_reason']}. {len(results)} episode(s) executed, 0 valid for evaluation."]
    lines += ["", "## Our own diagnostics (not from a paper)", "", ", ".join(f"{k} {v}" for k, v in m["diagnostics"].items())]
    if m["valid_evaluation"]:
        lines += ["", "| scene | selected | lifted | transported | median sim time (success) | failures |", "|---|---|---|---|---|---|"]
        for name in [*sorted({scene_type(r) for r in results}, reverse=True), "all"]:
            rs = [r for r in results if name in ("all", scene_type(r))]
            stages = " | ".join(f"{sum(r['stages'][k] for r in rs)}/{len(rs)}" for k in ("selected", "lifted", "transported"))
            times = [r["sim_time"] for r in rs if r["success"]]
            fails = Counter(r["failure_type"] for r in rs if not r["success"])
            lines.append(f"| {name} | {stages} | {f'{np.median(times):.1f} s' if times else '-'} | {', '.join(f'{k} {v}' for k, v in fails.items()) or '-'} |")
    lines += ["", f"Simulated time {t['sim_s_total']} s, wall-clock time {t['wall_s_total']} s (summed over episodes). "
              f"Inference requests {t['inference_requests']}, median round trip {t['inference_round_trip_ms_median']} ms, "
              f"of which model {t['inference_model_ms_median']} ms.", ""]
    if m["grasping_sr"]["supported"]:
        for name in ("all_dolls", "target_doll"):
            g = m["grasping_sr"][name]
            lines.append(f"Grasping SR ({name}): {g['value']} over {g['episodes_with_attempts']} episodes, {g['episodes_without_attempts']} without an attempt. "
                         f"Pooled: {g['pooled']['successes']}/{g['pooled']['attempts']}.")
    else:
        lines.append(f"Grasping SR: null ({m['grasping_sr']['reason']}).")
    lines.append(f"Action Steps, Retrieval Action Steps: null ({m['action_steps']['reason']}).")
    return "\n".join(lines)
