"""Scripted ORACLE, version 2: retrieves the target directly or first moves dolls that are in the way to the safe area.

It reads ground truth (docs/oracle.md lists what) and moves dolls by friction only: nothing is attached or teleported.
Its results are those of a reference controller with privileged information, never comparable with a VLA.

observe (arm at rest, exact poses) -> can the target be grasped directly? -> if not, choose one doll in the way ->
pick it, put it in the safe area, return, let the scene settle -> observe again -> ... -> target into the bin
If nothing can be picked up, the plush profile sweeps a doll aside with the open gripper, when a copy shows that this frees the target.

lookahead=True : a plan is first tried on a COPY of the simulator state and executed only if it works there, also with small arm
                 errors. Without the errors nearly every scene had some lucky grasp, even under another doll: useless as a demonstration.
lookahead=False: plans come from geometry alone, so grasps really fail. Source of failure and recovery recordings.
"""
from __future__ import annotations

from collections import Counter

import mujoco
import numpy as np

from plushbench.config import CONFIG
from plushbench.evaluate import PolicyStop
from plushbench.ik import SO101IK, top_down_rotation
from plushbench.oracle import CLOSED, GRASP_OFFSET, GRASP_Z, HOVER_Z, RELAXED, STRICT, OraclePolicy, wrap_pi
from plushbench.scene import PLUSH, describe, inside, instruction
from plushbench.sim import HOME, ROBOT_BODIES

OPEN = 0.9 if PLUSH else 0.7
REST = np.array([*HOME[:5], OPEN])         # arm folded back so the cameras see the tray. Gripper open: closing it would use up an attempt
YAWS = np.linspace(-np.pi, np.pi, 12, endpoint=False)
SHIFTS = (0.0, -0.008, 0.010, -0.016)      # along the doll's long axis (m)
OPENINGS = (0.7, 0.5)
# Plush models differ in width, so each grasp is fitted to the part of the doll between the jaws. Free width (m) at each opening (rad), measured
# on the gripper model 20 mm above the tips. The fixed jaw is 20 mm from the grasp frame.
WIDTHS = {0.5: 0.050, 0.7: 0.062, 0.9: 0.078}
FIXED_JAW, CLEARANCE, FINGER = 0.020, 0.006, 0.009
HEIGHTS = (-0.008, 0.0, 0.008)             # grasp heights from the centre of the doll (m); the low ones hold better on the way
TILTS = (0.0, 0.35, -0.35, 0.6, -0.6)      # hand leaning towards or away from the robot (rad): upright it hits the walls next to dolls at the edge
_k = np.arange(150) + 0.5
_z, _turn = 1 - _k / 75, np.pi * (1 + 5 ** 0.5) * _k
SPHERE = np.stack([np.cos(_turn) * np.sqrt(1 - _z ** 2), np.sin(_turn) * np.sqrt(1 - _z ** 2), _z], 1)      # even points on a unit sphere
CHECKED = 40                               # plans tried on the copy before a doll counts as "no working grasp found"
MAX_CLEARED = 3                            # dolls moved aside per episode, each at most once
MAX_PUSHES = 2                             # sweeps with the open gripper per episode, only when nothing can be picked up
PUSH_SECONDS = {"hover": 1.3, "down": 0.6, "sweep": 1.05, "up": 0.5, "rest": 1.0, "settle": 0.4}
MAX_TRIES = 2                              # picks of the same doll
SECONDS = {"hover": 1.5, "down": 1.0, "close": 0.6, "hold": 0.2, "up": 1.0, "carry": 2.8 if "bin_lift_z" in CONFIG.get("oracle", {}) else 1.8, "lower": 0.5, "open": 0.5, "leave": 0.5, "rest": 1.2, "settle": 0.4}
if PLUSH:                                  # 8.8 s instead of 10.7 s per doll: moving three away and fetching the target fits into 40 s
    SECONDS |= {"hover": 1.3, "down": 0.9, "hold": 0.1, "up": 0.8, "carry": 2.2, "open": 0.4, "leave": 0.4, "rest": 1.0, "settle": 0.3}
# Constant joint errors (rad) every accepted plan must survive: about 3 mm sideways and in height, 3 degrees of wrist turn. Our own choice.
ERRORS = np.array([[0, 0, 0, 0, 0, 0], [0.015, 0, 0, 0, 0.05, 0], [-0.015, 0, 0, 0, -0.05, 0], [0, 0.012, 0, 0, 0, 0], [0, -0.012, 0, 0, 0, 0]])
MAX_PUSH = 0.03                            # a plan that shifts another doll farther than this (m) is not a direct grasp
CO_LIFT = 0.015                            # another doll raised this much together with the grasped one: not a clean grasp


def clear_instruction(obj: str) -> dict:
    en, ko = describe(obj)
    return {"en": f"Pick up the {en} and put it in the marked area next to the tray.", "ko": f"{ko} 인형을 집어서 트레이 옆 표시된 곳에 놓아줘."}


def push_instruction(obj: str) -> dict:
    en, ko = describe(obj)
    return {"en": f"Push the {en} aside.", "ko": f"{ko} 인형을 옆으로 밀어줘."}


class RetrievalOracle(OraclePolicy):
    privileged = True

    def __init__(self, env, lookahead: bool = True):
        super().__init__(env)
        self.lookahead, self.name = lookahead, "oracle_v2" if lookahead else "oracle_v2_no_lookahead"
        self.settings = {"lookahead": lookahead, "max_cleared": MAX_CLEARED, "max_tries_per_doll": MAX_TRIES, "max_pushes": MAX_PUSHES if PLUSH and lookahead else 0, "plans_checked": CHECKED if lookahead else 0}

    def reset(self):
        self._gen, self.segments, self.stop_reason, self._step = None, [], None, 0

    def finish(self, info: dict) -> None:
        """The judge ends an episode while the last segment is still running."""
        if self.segments and self.segments[-1]["outcome"] == "interrupted":
            self.segments[-1].update(outcome="success" if info["success"] else f"episode_ended:{info['termination']}", end=self._step, after=self._scene(self.env.judge.target))

    def predict(self, observation, instruction):
        if self._gen is None:
            self._gen = self._run()
        try:
            action = next(self._gen)
        except StopIteration:
            raise PolicyStop(self.stop_reason or "finished_without_success") from None
        self._step += 1
        return action

    # ------------------------------------------------------------------ the episode
    def _run(self):
        env, sim, target = self.env, self.env.sim, self.env.judge.target
        self.ik, self._scratch, self._robot_ids = SO101IK(sim.model), mujoco.MjData(sim.model), {sim.model.body(n).id for n in ROBOT_BODIES}
        self._adr = {n: sim.model.jnt_qposadr[sim.model.body(n).jntadr[0]] for n in sim.object_names}
        self.cmd, moved, tries = HOME.copy(), [], Counter()
        while True:
            choice, observed = self._decide(target, moved, tries)
            if choice is None:
                self.stop_reason = observed["conclusion"]
                self.segments.append({"kind": "give_up", "object": None, "start": self._step, "end": self._step, "outcome": self.stop_reason, "decision": observed})
                return
            kind, obj, plan = choice
            seg = {"kind": kind, "object": obj, "instruction": {"retrieve": instruction, "clear": clear_instruction, "push": push_instruction}[kind](obj), "start": self._step,
                   "after_failure": bool(self.segments) and self.segments[-1]["outcome"] != "success", "decision": observed, "before": self._scene(target, obj)}
            self.segments.append(seg)
            seg["outcome"] = "interrupted"                 # stays if the episode ends inside this segment
            tries[obj] += kind != "push"
            seg["outcome"] = yield from self._execute(kind, obj, plan)
            if kind == "clear" and seg["outcome"] == "success":
                moved.append(obj)
            seg["end"], seg["after"] = self._step, self._scene(target)
            if kind == "retrieve" and seg["outcome"] == "success":
                for _ in range(3 * CONFIG["control_hz"]):  # the judge needs the doll at rest for a while and then ends the episode
                    yield self.cmd.copy()
                self.stop_reason = "judge_did_not_confirm"
                return

    def _execute(self, kind, obj, plan):
        """One pick and place on the real simulator state. Returns success or what went wrong, always with the arm back at rest."""
        sim, start = self.env.sim, self._heights(self.env.sim.data)
        if kind == "push":
            for goal, seconds in plan["push"]:
                yield from self._move(goal, seconds)
            return self._lost(sim.data) or "success"
        for goal, seconds in plan["pick"]:
            yield from self._move(goal, seconds)
        problem = self._lift_problem(sim.data, obj, start)
        if problem is None:
            for goal, seconds in plan["place"]:
                yield from self._move(goal, seconds)
        elif problem.startswith("lifted_together"):         # do not carry two dolls: put them back where they were
            for goal, seconds in plan["put_back"]:
                yield from self._move(goal, seconds)
        yield from self._move([*self.cmd[:5], OPEN], 0.3)
        yield from self._move(REST, SECONDS["rest"])
        yield from self._move(REST, SECONDS["settle"])
        return problem or self._place_problem(sim.data, kind, obj) or "success"

    # ------------------------------------------------------------------ decisions, made with the arm at rest
    def _decide(self, target, moved, tries):
        """((kind, object, plan) or None, what was considered)."""
        time_left = CONFIG["time_limit"] - self._step / CONFIG["control_hz"]
        picks_left = CONFIG["max_grasp_attempts"] - self.env.judge.attempts
        need = sum(SECONDS.values()) + 0.3
        seen = {"step": self._step, "time_left_s": round(time_left, 2), "picks_left": picks_left, "moved_before": list(moved)}
        if picks_left < 1 or time_left < need:
            return None, {**seen, "conclusion": "budget_used_up"}
        above = self._resting_on(target)
        plan, direct = self._best(target, "retrieve", tries[target], limit=16 if PLUSH and above else 8 if above else CHECKED)      # with a doll on top the result is only recorded
        seen.update(direct=direct, direct_plan_found=bool(plan), resting_on_target=above)
        in_the_way = Counter(direct["in_the_way"])
        for n in above:
            in_the_way[n] += 1000 + (round(1000 * self.env.sim.data.body(n).xpos[2]) if PLUSH else 0)      # must go first, the highest before the others
        seen["moved_doll_in_the_way"] = [n for n in moved if n in direct["in_the_way"]]
        free = [n for n in sorted(in_the_way, key=lambda n: (-in_the_way[n], n)) if n not in moved and tries[n] < MAX_TRIES]
        can_clear = CONFIG["safe_area"].get("enabled", True) and len(moved) < MAX_CLEARED and picks_left >= 2 and time_left >= 2 * need
        # large dolls lean on each other all the time: one that a tested plan neither lifts nor pushes away may stay
        wait = can_clear and (not (PLUSH and plan) and set(above) & set(free) or not self.lookahead and free and direct["best_cost"] >= 20)      # something must go first
        if plan and tries[target] < MAX_TRIES and not wait:
            return ("retrieve", target, plan), {**seen, "conclusion": "direct_grasp"}
        seen["candidates_to_clear"] = []
        if can_clear:
            for n in free[:4]:
                other, info = self._best(n, "clear", tries[n])
                why = {"object": n, "rests_on_target": n in above, "plans_blocked": direct["in_the_way"].get(n, 0), "plan_found": bool(other)}
                seen["candidates_to_clear"].append(why)
                if other:
                    return ("clear", n, other), {**seen, "conclusion": "clear_first", "chosen_because": why, "clear_plans": info}
        if plan and tries[target] < MAX_TRIES:             # nothing can be moved away, but a direct plan exists
            return ("retrieve", target, plan), {**seen, "conclusion": "direct_grasp_as_last_resort"}
        if PLUSH and self.lookahead and sum(s["kind"] == "push" for s in self.segments) < MAX_PUSHES and time_left >= sum(PUSH_SECONDS.values()) + need:
            for n in [n for n in sorted(in_the_way, key=lambda n: (-in_the_way[n], n)) if n not in moved][:2] or [target]:
                if push := self._push(n, target, tries[target]):
                    return ("push", n, push), {**seen, "conclusion": "push_aside"}
        return None, {**seen, "conclusion": "no_working_grasp_of_target" if not free else "nothing_in_the_way_can_be_moved" if can_clear else "clearing_budget_used_up"}

    def _resting_on(self, target) -> list[str]:
        """Dolls that touch the target and lie higher; for the plush models also the dolls on top of those."""
        m, d, names = self.env.sim.model, self.env.sim.data, self.env.sim.object_names
        touching = {(m.body(m.geom_bodyid[a]).name, m.body(m.geom_bodyid[b]).name) for c in d.contact[:d.ncon] for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1))}
        found, look = set(), [target]
        while look:
            low = look.pop()
            new = {n for n in names if (low, n) in touching and d.body(n).xpos[2] > d.body(low).xpos[2] + (0.015 if PLUSH else 0.008)} - found - {target}
            found |= new
            look += new if PLUSH else ()
        return sorted(found)

    def _best(self, obj, kind, failed_before, limit=CHECKED):
        """First plan, in order of predicted contacts, that passes. `in_the_way`: how many plans each other doll spoiled."""
        found, blockers, reasons, checked = self._grasps(obj), Counter(), Counter(), 0
        info = {"grasps_found": len(found), "best_cost": round(found[0][0], 1) if found else None}
        found = found[3 * failed_before:] or found[-1:]    # after a failure: a clearly different grasp
        chosen = None
        for cost, _, grasp, near in found[:limit]:
            plan = self._plan(obj, kind, grasp)
            if plan is None:
                reasons["place_not_reachable"] += 1
                continue
            checked += 1
            if not self.lookahead:
                chosen = {**plan, "cost": round(cost, 1)}
                blockers.update(near)
                break
            for error in ERRORS:
                problem, culprits = self._try_on_copy(kind, obj, plan, error)
                if PLUSH and kind == "clear" and problem == "placed_outside" and error is ERRORS[0]:      # it rolled after the release: aim that much to the other side, once
                    miss = self._scratch.body(obj).xpos[:2] - self._free_spot()
                    again = self._plan(obj, kind, grasp, miss) if np.linalg.norm(miss) < PLUSH["length"] else None
                    if again:
                        plan, (problem, culprits) = again, self._try_on_copy(kind, obj, again, error)
                if problem:
                    break
            if problem is None:
                chosen = {**plan, "cost": round(cost, 1)}
                break
            reasons[problem.split(":")[0]] += 1
            blockers.update(sorted(set(near) | set(culprits)))       # sorted: the order of a set differs between processes
        return chosen, {**info, "plans_checked": checked, "rejected": dict(reasons), "in_the_way": dict(blockers)}

    def _push(self, obj, target, failed_before):
        """First sweep that loses no doll under any arm error and after which the target can be picked up, seen on a copy."""
        sim = self.env.sim
        real, p, natural = sim.data, sim.data.body(obj).xpos.copy(), self._azimuth(sim.data.body(obj).xpos[:2]) + np.pi / 2
        for angle in np.arange(8) * np.pi / 4:
            way = np.array([np.cos(angle), np.sin(angle)])
            yaw = min((angle + np.pi / 2, angle - np.pi / 2), key=lambda y: abs(wrap_pi(y - natural)))      # both jaws side by side, like a rake
            for up, far in ((0.0, 0.06), (0.015, 0.09)):
                z, q, path = max(GRASP_Z, p[2] + up), None, []
                for s, h in ((0, 0.05), (0, 0), (far / 3, 0), (2 * far / 3, 0), (far, 0), (far, 0.06)):
                    ik = self.ik.solve([*(p[:2] + (s - 0.045) * way), z + h], top_down_rotation(yaw), q, restarts=2 if q is None else 0, max_iters=120, **self._tilted())
                    if not ik.success:
                        break
                    q = ik.qpos
                    path.append([*q, OPEN])
                if len(path) < 6:
                    continue
                t = PUSH_SECONDS
                push = [*zip(path, (t["hover"], t["down"], *[t["sweep"] / 3] * 3, t["up"])), (REST, t["rest"]), (REST, t["settle"])]
                after = None
                for error in ERRORS:
                    d = self._sweep_on_copy(push, error)
                    if self._lost(d):
                        break
                    after = after or d
                else:
                    if np.linalg.norm(after.body(obj).xpos[:2] - p[:2]) < 0.008:
                        continue
                    try:
                        sim.data = after                   # look at the expected result with the usual checks; the real state is not touched
                        plan, _ = self._best(target, "retrieve", failed_before, limit=16)
                    finally:
                        sim.data = real
                    if plan:
                        return {"push": push, "grasp": {"angle": round(float(angle), 3), "z": round(float(z), 4), "distance": far}}
        return None

    # ------------------------------------------------------------------ geometry
    def _grasps(self, obj):
        """Reachable vertical grasps in every direction: [(cost, n, grasp, dolls near the jaws)], fewest predicted contacts first."""
        sim, found = self.env.sim, []
        body = sim.data.body(obj)
        pos, axis = body.xpos.copy(), body.xmat.reshape(3, 3)[:, 0]
        natural, lying = self._azimuth(pos[:2]) + np.pi / 2, np.hypot(axis[0], axis[1]) > 0.5
        across = np.arctan2(axis[1], axis[0]) + np.pi / 2 if lying else natural
        if PLUSH:
            candidates = self._fitted(obj, pos, natural)
        else:
            candidates = []
            for turn in YAWS:
                yaw = wrap_pi(across + turn)
                off = abs(np.sin(turn)) if lying else 0.0      # 0: across the narrow side, 1: along the doll
                if off > 0.9:
                    continue
                for shift in SHIFTS if lying else (0.0,):
                    p = pos + shift * axis
                    xy = p[:2] + GRASP_OFFSET * np.array([np.cos(yaw), np.sin(yaw)])
                    candidates.append((yaw, xy, max(GRASP_Z, p[2] - 0.004), OPENINGS, 12 * off + 30 * abs(shift)))
        for tilt in TILTS if PLUSH else (0.0,):
            if sum(cost < 100 for cost, *_ in found) >= 10:      # enough grasps that miss the walls
                break
            away, s, c = self._azimuth(pos[:2]), np.sin(tilt), np.cos(tilt)
            turn = np.array([[np.cos(away), -np.sin(away), 0], [np.sin(away), np.cos(away), 0], [0, 0, 1]])
            lean = turn @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ turn.T
            for yaw, xy, z, openings, awkward in candidates:
                rot = lean @ top_down_rotation(yaw)
                low = self.ik.solve([*xy, z], rot, restarts=0, max_iters=80, **STRICT)
                if not low.success:
                    continue
                path = [low.qpos]
                for h in np.linspace(z, z + 0.045, 4)[1:]:
                    path.append(self.ik.solve([*xy, h], rot, path[-1], restarts=0, max_iters=80, **RELAXED).qpos)
                # above a pile the usual heights would lower the lifted doll again; there the gripper may tilt
                heights = [(h, RELAXED) for h in HOVER_Z] if not PLUSH else [(h, tol) for tol in (RELAXED, self._tilted()) for h in (z + 0.060, z + 0.050) if h > HOVER_Z[-1]] + [(h, RELAXED) for h in HOVER_Z if h > z + 0.045]
                hover = next((r.qpos for h, tol in heights if (r := self.ik.solve([*xy, h], rot, path[-1], restarts=0, max_iters=80, **tol)).success), None)
                if hover is None:
                    continue
                for opening in openings:
                    hits = [h for q in path for h in self._collisions(q, opening)]
                    hits += [h for g in np.arange(opening - 0.1, 0.2, -0.1) for h in self._collisions(path[0], g, (obj,))]
                    names = set(sim.object_names)
                    rigid = sum(not (set(h) & names) for h in hits)
                    near = sorted({n for h in hits for n in h if n in names and n != obj})
                    cost = 100 * rigid + 5 * sum(obj in h for h in hits) + 4 * len(near) + len(hits) + awkward + 10 * abs(tilt) + abs(wrap_pi(yaw - natural)) + (opening < 0.6) * 0.2
                    found.append((cost, len(found), {"opening": opening, "yaw": yaw, "hover": hover, "path": path[::-1], "z": z}, near))
        return sorted(found, key=lambda f: f[:2])

    def _surface(self, obj) -> np.ndarray:
        """Points on the collision ellipsoids of a doll, world frame."""
        m, d = self.env.sim.model, self.env.sim.data
        geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(obj).id and m.geom_contype[g]]
        return np.concatenate([d.geom_xpos[g] + (SPHERE * m.geom_size[g]) @ d.geom_xmat[g].reshape(3, 3).T for g in geoms])

    def _fitted(self, obj, pos, natural):
        """[(yaw, xy, z, openings, penalty)]: the fixed jaw just outside the doll, only where the open gripper is wide enough."""
        points, out = self._surface(obj), []
        heights = list(dict.fromkeys(max(GRASP_Z, pos[2] + h) for h in HEIGHTS))
        for yaw in (wrap_pi(natural + turn) for turn in YAWS):
            closing, along = np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)])
            u, v = (points[:, :2] - pos[:2]) @ closing, (points[:, :2] - pos[:2]) @ along
            for shift in (0.0, 0.009, -0.009, 0.018, -0.018):
                for k, z in enumerate(heights):
                    between = u[(abs(v - shift) < FINGER) & (points[:, 2] > z - 0.003)]
                    if len(between) < 5 or not between.min() < 0 < between.max():
                        continue
                    width = float(np.ptp(between))
                    openings = [o for o, free in WIDTHS.items() if free >= width + 1.5 * CLEARANCE][:2]
                    if openings:
                        xy = pos[:2] + shift * along + (between.min() - CLEARANCE + FIXED_JAW) * closing
                        out.append((yaw, xy, z, openings, 200 * width + 100 * abs(shift) + 200 * abs(between.min() + between.max()) + 2 * k))
        return out

    def _plan(self, obj, kind, g, miss=(0, 0)):
        """Waypoints [(joint goal, seconds)] or None when the place is out of reach."""
        path, opening, s = g["path"], g["opening"], SECONDS
        spot, z = (np.array(CONFIG["bin"]["center"]), CONFIG.get("oracle", {}).get("bin_drop_z", 0.065)) if kind == "retrieve" else (self._free_spot(), self._held_height(obj, g) if PLUSH else 0.028)
        if spot is None:
            return None
        spot = spot - miss
        turn = self._azimuth(spot) - self._azimuth(self.ik.forward(g["hover"])[0][:2])
        q = np.array(g["hover"])
        q[0] = -self._azimuth(spot)                        # turn only the base, so the doll is not swung around
        cfg, tilted = CONFIG.get("oracle", {}), self._tilted()
        place_ik = tilted if kind == "retrieve" else RELAXED
        for yaw in (g["yaw"] + turn, g["yaw"] + turn + 0.6, g["yaw"] + turn - 0.6):
            over_z = cfg.get("bin_hover_z" if kind == "retrieve" else "clear_hover_z", 0.085)
            over = self.ik.solve([*spot, over_z], top_down_rotation(yaw), q, **place_ik)
            down = self.ik.solve([*spot, z], top_down_rotation(yaw), over.qpos, **place_ik)
            if over.success and down.success:
                break
        else:
            return None
        pick = [([*g["hover"], opening], s["hover"]), *(([*p, opening], s["down"] / len(path)) for p in path), ([*path[-1], CLOSED], s["close"]), ([*path[-1], CLOSED], s["hold"]),
                *(([*p, CLOSED], s["up"] / len(path)) for p in [*path[-2::-1], g["hover"]])]
        place = [([*over.qpos, CLOSED], s["carry"]), ([*down.qpos, CLOSED], s["lower"]), ([*down.qpos, OPEN], s["open"]), ([*over.qpos, OPEN], s["leave"])]
        if lift_z := cfg.get("bin_lift_z"):       # straight up, turn, then out over the wall
            up = self.ik.solve([*self.ik.forward(g["hover"])[0][:2], lift_z], top_down_rotation(g["yaw"]), g["hover"], **tilted)
            if not up.success:
                return None
            if PLUSH:                             # come from above: on the direct way the arm swept dolls off the pile
                pick[:1] = [([*up.qpos, opening], 0.65 * s["hover"]), ([*g["hover"], opening], 0.35 * s["hover"])]
            place[:1] = [([*up.qpos, CLOSED], 0.3 * s["carry"]), ([over.qpos[0], *up.qpos[1:], CLOSED], 0.35 * s["carry"]), ([*over.qpos, CLOSED], 0.35 * s["carry"])]
        back = [*(([*p, CLOSED], s["down"] / len(path)) for p in path), ([*path[-1], opening], s["open"]), ([*g["hover"], opening], s["up"])]
        return {"pick": pick, "place": place, "put_back": back, "grasp": {"yaw": round(float(g["yaw"]), 3), "z": round(float(g["z"]), 4), "opening": opening}}

    def _tilted(self) -> dict:
        cfg = CONFIG.get("oracle", {})
        return {**RELAXED, "rot_tol": cfg.get("bin_rot_tol", RELAXED["rot_tol"]), "rot_weight": cfg.get("bin_rot_weight", RELAXED["rot_weight"])}

    def _held_height(self, obj, g) -> float:
        """Gripper height at which the held doll just touches the table."""
        return g["z"] - float(self._surface(obj)[:, 2].min()) + 0.004

    def _free_spot(self):
        """Place in the safe area farthest from other dolls, or None when it is full."""
        if not CONFIG["safe_area"].get("enabled", True):
            return None
        area, dolls = CONFIG["safe_area"], [self.env.sim.data.body(n).xpos[:2] for n in self.env.sim.object_names]
        if PLUSH:                                          # the ends first, then the widest gap: dolls land up to 25 mm off, and three must fit
            spots = [np.array(area["center"]) + [x, y] for x in np.linspace(-1, 1, 9) * (area["half"][0] - 0.015) for y in (0.0, 0.012, -0.012)]
            room = [min(np.linalg.norm(s - p) for p in dolls) for s in spots]
            fits = [(abs(s[0] - area["center"][0]) > 0.06, r - 2 * abs(s[1] - area["center"][1]), -i) for i, (s, r) in enumerate(zip(spots, room)) if r > 0.6 * PLUSH["length"]]
            return spots[-max(fits)[2]] if fits else None
        spots = [np.array([area["center"][0] + x * (area["half"][0] - 0.02), area["center"][1]]) for x in np.linspace(-1, 1, 7)]
        room = [min(np.linalg.norm(s - p) for p in dolls) for s in spots]
        return spots[int(np.argmax(room))] if max(room) > 0.045 else None

    # ------------------------------------------------------------------ checks, the same on the copy and in reality
    def _heights(self, d):
        return {n: float(d.body(n).xpos[2]) for n in self.env.sim.object_names}

    def _lift_problem(self, d, obj, start):
        rise = {n: float(d.body(n).xpos[2]) - z for n, z in start.items()}
        if not self.env.sim.grasp_state(obj, d).is_grasping or rise[obj] < 0.03:
            return "missed_or_slipped"
        along = [n for n in rise if n != obj and rise[n] > CO_LIFT]
        return "lifted_together:" + ",".join(along) if along else None

    def _place_problem(self, d, kind, obj):
        at = {n: d.body(n).xpos for n in self.env.sim.object_names}
        ceiling = CONFIG["bin"]["wall_height"] if kind == "retrieve" else 0.04
        if not inside(CONFIG["bin" if kind == "retrieve" else "safe_area"], at[obj]) or at[obj][2] > ceiling or any(vars(self.env.sim.grasp_state(obj, d)).values()):
            return "placed_outside"
        if any(inside(CONFIG["bin"], p) for n, p in at.items() if n != obj):
            return "another_doll_in_bin"
        lost = [n for n, p in at.items() if n != obj and not (inside(CONFIG["tray"], p, -0.005) or inside(CONFIG["safe_area"], p, -0.01))]
        return "pushed_out_of_tray:" + ",".join(lost) if lost else None

    def _lost(self, d):
        """Dolls that are in the bin or outside of the tray and the clearing area."""
        at = {n: d.body(n).xpos for n in self.env.sim.object_names}
        lost = [n for n, p in at.items() if inside(CONFIG["bin"], p) or p[2] < 0 or not (inside(CONFIG["tray"], p, -0.005) or inside(CONFIG["safe_area"], p, -0.01))]
        return "pushed_out_of_tray:" + ",".join(lost) if lost else None

    def _sweep_on_copy(self, push, error):
        """State after the waypoints, with the common controller's rate limit."""
        m, d, hz, act = self.env.sim.model, mujoco.MjData(self.env.sim.model), CONFIG["control_hz"], self.env.sim.act
        mujoco.mj_copyData(d, m, self.env.sim.data)
        a, dmax, n_sub = self.cmd.copy(), CONFIG["max_joint_speed"] / hz, round(1 / hz / m.opt.timestep)
        for goal, seconds in push:
            n = max(1, round(seconds * hz))
            for i in range(1, n + 1):
                s, prev = i / n, d.ctrl[act].copy()
                want = np.clip(np.clip(a + (np.asarray(goal) - a) * s * s * (3 - 2 * s) + error, prev - dmax, prev + dmax), self.env.limits[:, 0], self.env.limits[:, 1])
                for k in range(1, n_sub + 1):
                    d.ctrl[act] = prev + (want - prev) * k / n_sub
                    mujoco.mj_step(m, d)
            a = np.asarray(goal, float)
        mujoco.mj_forward(m, d)
        return d

    def _try_on_copy(self, kind, obj, plan, error):
        """Runs the plan on a copy of the simulator state, with the common controller's rate limit. (problem or None, other dolls involved)"""
        m, d, start, hz = self.env.sim.model, self._scratch, self._heights(self.env.sim.data), CONFIG["control_hz"]
        mujoco.mj_copyData(d, m, self.env.sim.data)
        cmd, dmax, touched, n_sub = self.cmd.copy(), CONFIG["max_joint_speed"] / hz, set(), round(1 / hz / m.opt.timestep)
        names, low, high = {m.body(n).id: n for n in start if n != obj}, self.env.limits[:, 0], self.env.limits[:, 1]

        def pushed():
            return [n for n in start if n != obj and np.linalg.norm(d.body(n).xpos[:2] - before[n]) > MAX_PUSH]

        def go(goals, hopeless=lambda goal: False):
            nonlocal cmd
            for goal, seconds in goals:
                a, b, n = cmd.copy(), np.asarray(goal, float), max(1, round(seconds * hz))
                for i in range(1, n + 1):
                    s = i / n
                    want, prev = a + (b - a) * s * s * (3 - 2 * s), d.ctrl[self.env.sim.act].copy()
                    want = np.clip(np.clip(want + error, prev - dmax, prev + dmax), low, high)
                    for k in range(1, n_sub + 1):
                        d.ctrl[self.env.sim.act] = prev + (want - prev) * k / n_sub
                        mujoco.mj_step(m, d)
                    for c in d.contact[:d.ncon]:
                        pair = {int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])}
                        if pair & self._robot_ids:
                            touched.update(names[p] for p in pair if p in names)
                cmd = b.copy()
                if hopeless(goal):
                    break
            mujoco.mj_kinematics(m, d)

        before = {n: d.body(n).xpos[:2].copy() for n in start}
        # most plans fail, so stop as soon as that is certain: a neighbour pushed away, or nothing between the closed jaws
        go(plan["pick"], (lambda goal: pushed() or goal[5] == CLOSED and not self.env.sim.grasp_state(obj, d).is_grasping) if PLUSH else lambda goal: False)
        problem = self._lift_problem(d, obj, start)
        if (problem is None or PLUSH) and (moved := pushed()):
            problem = "pushes_neighbours:" + ",".join(moved)
        if problem is None:
            go([*plan["place"], (REST, SECONDS["rest"]), (REST, SECONDS["settle"])])
            problem = self._place_problem(d, kind, obj)
        along = problem.split(":")[1].split(",") if problem and ":" in problem else []
        return problem, sorted(touched | set(along))

    # ------------------------------------------------------------------ analysis only, never given to a policy that learns
    def _scene(self, target, obj=None) -> dict:
        sim = self.env.sim
        return {"step": self._step, "object_pos": {n: sim.data.body(n).xpos.round(4).tolist() for n in sim.object_names}, "target_visibility": sim.visibility("external", target),
                "object_visible_px": sim.visibility("external", obj)["visible_px"] if obj else None}
