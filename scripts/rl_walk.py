"""Three tiny RL agents that learn to walk through a GitHub contribution graph.

Environment
    The last year of contributions as a 7 x ~53 grid (rows = weekdays,
    columns = weeks). The agent starts on the first week and moves one week
    forward per step, choosing to go up, stay, or go down a weekday.
    Reward = contribution level (0-4) of the cell it steps on.
    An episode ends at the last week, so a path is a walk through the year.

Agents (same epsilon-greedy schedule, same number of real episodes)
    Q-learning   model-free, one update per real step.
    Dyna-Q       Q-learning + a learned model of the environment: after every
                 real step it replays 20 remembered transitions as extra
                 updates ("planning"), so reward propagates back much faster.
    GRPO         policy gradient with group-relative advantages (the method
                 used to post-train reasoning LLMs): a softmax policy samples a
                 group of 8 walks, scores each against the group mean, and
                 pushes up the above-average ones. No value function.
    The exact optimum is computed with dynamic programming as a reference.

Output
    Animated SVGs (light + dark) that replay both agents' greedy policies at
    several checkpoints during training, plus their learning curves.

Pure standard library, so the GitHub Action only needs Python.

Usage:
    python scripts/rl_walk.py --user HoangVo-Prog --out dist
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import random
import re
import urllib.request
from pathlib import Path

ROWS = 7
ACTIONS = (-1, 0, 1)  # up, stay, down (one weekday), always one week forward
LEVELS = {
    "NONE": 0,
    "FIRST_QUARTILE": 1,
    "SECOND_QUARTILE": 2,
    "THIRD_QUARTILE": 3,
    "FOURTH_QUARTILE": 4,
}

Grid = list[list[int | None]]

# ---------------------------------------------------------------- data


def fetch_graphql(user: str, token: str) -> tuple[Grid, list[str]]:
    query = """
    query($login: String!) {
      user(login: $login) {
        contributionsCollection {
          contributionCalendar {
            weeks { firstDay contributionDays { weekday contributionLevel } }
          }
        }
      }
    }"""
    req = urllib.request.Request(
        "https://api.github.com/graphql",
        data=json.dumps({"query": query, "variables": {"login": user}}).encode(),
        headers={"Authorization": f"bearer {token}", "User-Agent": "rl-walk"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.load(r)
    weeks = data["data"]["user"]["contributionsCollection"]["contributionCalendar"]["weeks"]
    grid: Grid = [[None] * len(weeks) for _ in range(ROWS)]
    for c, week in enumerate(weeks):
        for day in week["contributionDays"]:
            grid[day["weekday"]][c] = LEVELS[day["contributionLevel"]]
    return grid, [w["firstDay"] for w in weeks]


def fetch_html(user: str) -> tuple[Grid, list[str]]:
    req = urllib.request.Request(
        f"https://github.com/users/{user}/contributions",
        headers={"User-Agent": "rl-walk"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        html = r.read().decode()
    cells, dates = {}, {}
    for td in re.findall(r"<td[^>]*ContributionCalendar-day[^>]*>", html):
        pos = re.search(r'id="contribution-day-component-(\d+)-(\d+)"', td)
        lvl = re.search(r'data-level="(\d)"', td)
        date = re.search(r'data-date="([\d-]+)"', td)
        if pos and lvl:
            r_, c_ = int(pos[1]), int(pos[2])
            cells[(r_, c_)] = int(lvl[1])
            if date:
                dates[c_] = min(dates.get(c_, date[1]), date[1])
    if not cells:
        raise RuntimeError("could not parse contribution calendar")
    cols = max(c for _, c in cells) + 1
    grid = [[cells.get((r, c)) for c in range(cols)] for r in range(ROWS)]
    return grid, [dates.get(c, "") for c in range(cols)]


def fetch(user: str) -> tuple[Grid, list[str]]:
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        try:
            return fetch_graphql(user, token)
        except Exception as e:  # fall back to the public page
            print(f"graphql failed ({e}); falling back to HTML")
    return fetch_html(user)


# ---------------------------------------------------------------- env


class YearWalk:
    def __init__(self, grid: Grid, start_row: int = 3):
        self.grid = grid
        self.cols = len(grid[0])
        self.start = (start_row, 0)

    def reward(self, r: int, c: int) -> int:
        return self.grid[r][c] or 0  # missing (future) days are worth 0

    def step(self, state: tuple[int, int], a: int) -> tuple[tuple[int, int], int, bool]:
        r, c = state
        r = min(ROWS - 1, max(0, r + ACTIONS[a]))
        c += 1
        return (r, c), self.reward(r, c), c == self.cols - 1

    def optimal_return(self) -> int:
        # V[r] = best return-to-go from (r, c); sweep backwards over columns
        v = [0] * ROWS
        for c in range(self.cols - 2, -1, -1):
            v = [
                max(self.reward(nr, c + 1) + v[nr]
                    for nr in {min(ROWS - 1, max(0, r + d)) for d in ACTIONS})
                for r in range(ROWS)
            ]
        return v[self.start[0]] + self.reward(*self.start)


# ---------------------------------------------------------------- agents

PLANNING_STEPS = 20  # Dyna-Q: simulated updates from the learned model per real step
GRPO_GROUP, GRPO_LR = 8, 2.0
AGENTS = ("q", "grpo", "dyna")  # draw order: Dyna-Q on top
NAMES = {"q": "Q-learning", "grpo": "GRPO", "dyna": "Dyna-Q"}


def rollout(env: YearWalk, q, eps: float, rng: random.Random, learn: bool,
            alpha: float = 0.5, model: dict | None = None,
            planning: int = 0) -> tuple[list[tuple[int, int]], int]:
    """One episode. With a model and planning > 0 this is Dyna-Q: after every
    real step it replays `planning` remembered transitions as extra updates."""
    s = env.start
    path, ret = [s], env.reward(*s)
    done = False
    while not done:
        qs = q[s]
        if rng.random() < eps:
            a = rng.randrange(len(ACTIONS))
        else:
            best = max(qs)
            a = rng.choice([i for i, x in enumerate(qs) if x == best])
        s2, rew, done = env.step(s, a)
        if learn:
            target = rew if done else rew + max(q[s2])
            qs[a] += alpha * (target - qs[a])
            if model is not None:
                model[(s, a)] = (s2, rew, done)  # deterministic env: last outcome is exact
                keys = list(model)
                for _ in range(planning):
                    ps, pa = keys[rng.randrange(len(keys))]
                    ns, nr, nd = model[(ps, pa)]
                    t = nr if nd else nr + max(q[ns])
                    q[ps][pa] += alpha * (t - q[ps][pa])
        path.append(s2)
        ret += rew
        s = s2
    return path, ret


def train(env: YearWalk, episodes: int, seed: int, planning: int = 0):
    """Q-learning (planning=0) or Dyna-Q. Returns greedy-policy checkpoints and
    the greedy learning curve. Both agents get the same real-episode budget."""
    rng = random.Random(seed)
    q = {(r, c): [0.0] * len(ACTIONS) for r in range(ROWS) for c in range(env.cols)}
    model = {} if planning else None
    snaps, curve = [], []
    for ep in range(0, episodes + 1):  # ep 0 = untrained policy
        eps = max(0.05, 1.0 - ep / (0.7 * episodes))
        if ep > 0:
            rollout(env, q, eps, rng, learn=True, model=model, planning=planning)
        if ep in checkpoints(episodes) or ep % max(1, episodes // 200) == 0:
            path, g = rollout(env, q, 0.0, random.Random(seed + planning), learn=False)
            curve.append((ep, g))
            if ep in checkpoints(episodes):
                snaps.append({"episode": ep, "path": path, "return": g})
    return snaps, curve


def train_grpo(env: YearWalk, episodes: int, seed: int,
               group: int = GRPO_GROUP, lr: float = GRPO_LR):
    """GRPO on a tabular softmax policy; one update per group of episodes, so
    the real-episode budget matches the other agents."""
    rng = random.Random(seed)
    logits = {(r, c): [0.0] * len(ACTIONS) for r in range(ROWS) for c in range(env.cols)}
    snaps, curve, batch = [], [], []
    for ep in range(0, episodes + 1):
        if ep > 0:
            s, ret, steps, done = env.start, env.reward(*env.start), [], False
            while not done:
                z = logits[s]
                m = max(z)
                w = [math.exp(x - m) for x in z]
                tot = sum(w)
                p = [x / tot for x in w]
                a = rng.choices(range(len(ACTIONS)), p)[0]
                steps.append((s, a, p))
                s, rew, done = env.step(s, a)
                ret += rew
            batch.append((ret, steps))
            if len(batch) == group:
                rets = [b[0] for b in batch]
                mu = sum(rets) / group
                sd = (sum((x - mu) ** 2 for x in rets) / group) ** 0.5 or 1.0
                for ret_i, steps_i in batch:
                    adv = (ret_i - mu) / sd
                    for st, a, p in steps_i:
                        for b in range(len(ACTIONS)):
                            logits[st][b] += lr * adv / group * ((b == a) - p[b])
                batch = []
        if ep in checkpoints(episodes) or ep % max(1, episodes // 200) == 0:
            path, g = rollout(env, logits, 0.0, random.Random(seed + 1), learn=False)
            curve.append((ep, g))
            if ep in checkpoints(episodes):
                snaps.append({"episode": ep, "path": path, "return": g})
    return snaps, curve


def checkpoints(episodes: int) -> list[int]:
    return sorted({0, episodes // 32, episodes // 10, episodes // 4, episodes})


# ---------------------------------------------------------------- render

# Colors validated with the dataviz palette checker: the blue ramps are ordinal
# (light end clears 2:1 on the surface), and the orange agent path separates
# from every blue step under all CVD simulations. The baseline agent is a
# neutral gray; GRPO's aqua passes all-pairs CVD checks against blue and orange.
THEMES = {
    "light": {
        "surface": "#ffffff",
        "empty": "#eef1f4",
        "cells": ["#84b9f3", "#519ced", "#2370cd", "#0f4a96"],
        "dyna": "#e8590c",
        "grpo": "#0f9d76",
        "q": "#59636e",
        "ink": "#1f2328",
        "ink2": "#656d76",
        "hair": "#d8dee4",
    },
    "dark": {
        "surface": "#0d1117",
        "empty": "#1b2129",
        "cells": ["#1757ac", "#2370cd", "#519ced", "#9dc8f7"],
        "dyna": "#e76624",
        "grpo": "#00a888",
        "q": "#9198a1",
        "ink": "#e6edf3",
        "ink2": "#8d96a0",
        "hair": "#30363d",
    },
}

FONT = ("-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans',Helvetica,Arial,"
        "sans-serif")
CELL, GAP = 12, 2.5
STEP = CELL + GAP
MX = 8                       # side margin
GRID_TOP = 88
SCORE_END = {"dyna": 100, "grpo": 90, "q": 124}  # right edge of each live score
SLOTS = (2.4, 2.4, 2.4, 2.4, 5.0)  # seconds per checkpoint; the last one lingers


def _month_labels(week_dates: list[str]) -> list[tuple[int, str]]:
    labels, last = [], None
    for c, d in enumerate(week_dates):
        if not d:
            continue
        m = dt.date.fromisoformat(d).strftime("%b")
        if m != last:
            labels.append((c, m))
            last = m
    # drop a label squeezed against the next one (partial first month)
    return [lab for i, lab in enumerate(labels)
            if i + 1 >= len(labels) or labels[i + 1][0] - lab[0] >= 3]


def _pts(points) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in points)


def render(grid: Grid, week_dates: list[str], snaps: dict, curves: dict, optimal: int,
           theme: str, stamp: str) -> str:
    t = THEMES[theme]
    cols = len(grid[0])
    gw = cols * STEP - GAP
    gh = ROWS * STEP - GAP
    width = gw + 2 * MX
    right = MX + gw

    stage_y = GRID_TOP + gh + 30
    curve_top = stage_y + 44
    curve_h = 56
    axis_y = curve_top + curve_h + 18
    height = axis_y + 30

    n = len(snaps["dyna"])
    slots = SLOTS[-n:] if n <= len(SLOTS) else (2.4,) * n
    total = sum(slots)
    windows, acc = [], 0.0
    for s in slots:
        windows.append((acc / total * 100, (acc + s) / total * 100, min(1.8, s * 0.6) / total * 100))
        acc += s

    def center(r, c):
        return MX + c * STEP + CELL / 2, GRID_TOP + r * STEP + CELL / 2

    # learning curves on a sqrt episode axis, so the fast early phase is visible
    last_ep = curves["dyna"][-1][0]
    allg = [g for k in AGENTS for _, g in curves[k]]
    lo = max(0, min(allg) - 2)
    span = max(1, max(optimal, max(allg)) - lo)

    def cxy(ep, g):
        return (MX + (ep / max(1, last_ep)) ** 0.5 * gw,
                curve_top + curve_h - (g - lo) / span * curve_h)

    css = [
        f"text{{font-family:{FONT};fill:{t['ink2']};font-size:14px}}",
        f".ink{{fill:{t['ink']}}}",
        ".num{font-variant-numeric:tabular-nums}",
        ".b{font-weight:600}",
    ]
    body = []

    # header: title + subtitle left, live scores right
    body.append(f'<text x="{MX}" y="25" class="ink b" font-size="19">'
                f'Learning to walk my year of commits</text>')
    body.append(f'<text x="{MX}" y="49">Three learners, same {last_ep} episodes '
                f'· one step = one week · reward = activity</text>')
    body.append(f'<text x="{right}" y="49" text-anchor="end">return · best possible {optimal}</text>')
    score_x = {"dyna": right - 384, "grpo": right - 252, "q": right - 124}
    for k in AGENTS:
        x = score_x[k]
        body.append(f'<line x1="{x}" y1="21" x2="{x + 14}" y2="21" stroke="{t[k]}" '
                    f'stroke-width="3" stroke-linecap="round"/>')
        body.append(f'<text x="{x + 21}" y="26" class="ink">{NAMES[k]}</text>')

    # month labels
    for c, m in _month_labels(week_dates):
        body.append(f'<text x="{MX + c * STEP:.1f}" y="{GRID_TOP - 9}" font-size="13">{m}</text>')

    # contribution grid
    for r in range(ROWS):
        for c in range(cols):
            lvl = grid[r][c]
            if lvl is None:
                continue
            fill = t["empty"] if lvl == 0 else t["cells"][lvl - 1]
            body.append(f'<rect x="{MX + c * STEP:.1f}" y="{GRID_TOP + r * STEP:.1f}" '
                        f'width="{CELL}" height="{CELL}" rx="2.5" fill="{fill}"/>')

    # intensity legend, right side of the stage row
    lx = right - 5 * (CELL + 3) - 30
    body.append(f'<text x="{lx - 6}" y="{stage_y}" text-anchor="end" font-size="13">less</text>')
    for i, fill in enumerate([t["empty"], *t["cells"]]):
        body.append(f'<rect x="{lx + i * (CELL + 3):.1f}" y="{stage_y - 10}" width="{CELL}" '
                    f'height="{CELL}" rx="2.5" fill="{fill}"/>')
    body.append(f'<text x="{lx + 5 * (CELL + 3) + 3}" y="{stage_y}" font-size="13">more</text>')

    # stage row: checkpoint labels (inactive state)
    body.append(f'<text x="{MX}" y="{stage_y}">after</text>')
    stage_x = []
    x = MX + 44
    for snap in snaps["dyna"]:
        label = f'{snap["episode"]}'
        stage_x.append((x, label))
        x += 13 + 8.6 * len(label)
    body.append(f'<text x="{x + 3}" y="{stage_y}">episodes</text>')
    for sx, label in stage_x:
        body.append(f'<text x="{sx:.1f}" y="{stage_y}" class="num">{label}</text>')

    # learning curves: baseline, best-possible reference, faint full curves, ticks
    oy = cxy(0, optimal)[1]
    body.append(f'<text x="{MX}" y="{curve_top - 14}">greedy return during training '
                f'(episodes on a √ scale)</text>')
    body.append(f'<line x1="{MX}" y1="{curve_top + curve_h}" x2="{right}" y2="{curve_top + curve_h}" '
                f'stroke="{t["hair"]}" stroke-width="1"/>')
    body.append(f'<line x1="{MX}" y1="{oy:.1f}" x2="{right}" y2="{oy:.1f}" stroke="{t["ink2"]}" '
                f'stroke-width="1.5" stroke-dasharray="6 4"/>')
    body.append(f'<text x="{right}" y="{oy - 7:.1f}" text-anchor="end" font-size="13">'
                f'best possible {optimal}</text>')
    for k in AGENTS:
        body.append(f'<polyline points="{_pts(cxy(*p) for p in curves[k])}" fill="none" '
                    f'stroke="{t["hair"]}" stroke-width="2" stroke-linejoin="round"/>')
    for tick in (0, 25, 100, 200, 400, 800):
        if tick > last_ep:
            continue
        tx = cxy(tick, lo)[0]
        anchor = "start" if tick == 0 else "end" if tick == last_ep else "middle"
        body.append(f'<text x="{tx:.1f}" y="{axis_y}" text-anchor="{anchor}" font-size="13" '
                    f'class="num">{tick}</text>')
    body.append(f'<text x="{MX}" y="{height - 4}" font-size="13">retrained daily · {stamp}</text>')
    hits = []
    for k in ("dyna", "grpo", "q"):
        first = next((ep for ep, g in curves[k] if g == optimal), None)
        hits.append(f"{NAMES[k]} ep {first}" if first is not None else f"{NAMES[k]} not within {last_ep}")
    body.append(f'<text x="{right}" y="{height - 4}" text-anchor="end" font-size="13">'
                f'best path first found: {" · ".join(hits)}</text>')

    # animated checkpoints
    for i in range(n):
        a, b, d = windows[i]
        e = 0.01
        css.append(
            f"@keyframes v{i}{{0%,{a:.2f}%{{opacity:0}}{a + e:.2f}%,{b - e:.2f}%{{opacity:1}}"
            f"{b:.2f}%,100%{{opacity:0}}}}"
            f".v{i}{{opacity:0;animation:v{i} {total}s linear infinite}}"
        )
        group = [f'<g class="v{i}">']
        for k in AGENTS:
            snap = snaps[k][i]
            pts = [center(r, c) for r, c in snap["path"]]
            length = sum(((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
                         for (x1, y1), (x2, y2) in zip(pts, pts[1:]))
            dpath = f"M{pts[0][0]:.1f} {pts[0][1]:.1f}" + "".join(
                f" L{x:.1f} {y:.1f}" for x, y in pts[1:])
            cid = f"{k}{i}"
            css.append(
                f"@keyframes d{cid}{{0%,{a:.2f}%{{stroke-dashoffset:{length:.1f}}}"
                f"{a + d:.2f}%,100%{{stroke-dashoffset:0}}}}"
                f"@keyframes m{cid}{{0%,{a:.2f}%{{offset-distance:0%}}"
                f"{a + d:.2f}%,100%{{offset-distance:100%}}}}"
                f".d{cid}{{stroke-dasharray:{length:.1f};animation:d{cid} {total}s linear infinite}}"
                f".m{cid}{{offset-path:path('{dpath}');animation:m{cid} {total}s linear infinite}}"
            )
            hero = k == "dyna"
            sw = 2.5 if hero else 2
            part = [p for p in curves[k] if p[0] <= snap["episode"]]
            px, py = cxy(*part[-1])
            group += [
                # path with a surface-colored halo so it stays legible over any cell
                f'<polyline class="d{cid}" points="{_pts(pts)}" fill="none" stroke="{t["surface"]}" '
                f'stroke-width="{sw + 3.5}" stroke-linejoin="round" stroke-linecap="round"/>',
                f'<polyline class="d{cid}" points="{_pts(pts)}" fill="none" stroke="{t[k]}" '
                f'stroke-width="{sw}" stroke-linejoin="round" stroke-linecap="round"/>',
                f'<circle class="m{cid}" r="{5 if hero else 4}" fill="{t[k]}" '
                f'stroke="{t["surface"]}" stroke-width="2"/>',
                # live score in the header
                f'<text x="{score_x[k] + SCORE_END[k]}" y="27" text-anchor="end" '
                f'class="ink b num" font-size="24">{snap["return"]}</text>',
                # learning curve up to this checkpoint
                f'<polyline points="{_pts(cxy(*p) for p in part)}" fill="none" stroke="{t[k]}" '
                f'stroke-width="{sw}" stroke-linejoin="round" stroke-linecap="round"/>',
                f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="{t[k]}" '
                f'stroke="{t["surface"]}" stroke-width="2"/>',
            ]
        sx, label = stage_x[i]
        group += [
            f'<rect x="{sx - 5:.1f}" y="{stage_y - 15.5}" width="{8.6 * len(label) + 10:.1f}" '
            f'height="20" rx="10" fill="{t["surface"]}" stroke="{t["dyna"]}" stroke-width="1.5"/>',
            f'<text x="{sx:.1f}" y="{stage_y}" class="ink b num">{label}</text>',
            "</g>",
        ]
        body.append("".join(group))

    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" '
        f'viewBox="0 0 {width:.0f} {height:.0f}" role="img">',
        "<title>Dyna-Q, GRPO and Q-learning agents learning to walk through a year of GitHub "
        "activity</title>",
        "<style>" + "".join(css) + "</style>",
        *body,
        "</svg>",
    ])


# ---------------------------------------------------------------- main


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--user", default="HoangVo-Prog")
    p.add_argument("--out", default="dist")
    p.add_argument("--episodes", type=int, default=800)
    p.add_argument("--grid-json", help="use a saved {grid, weeks} file instead of fetching")
    p.add_argument("--save-grid", help="write the fetched {grid, weeks} to this file")
    args = p.parse_args()

    if args.grid_json:
        saved = json.loads(Path(args.grid_json).read_text())
        grid, weeks = saved["grid"], saved["weeks"]
    else:
        grid, weeks = fetch(args.user)
    if args.save_grid:
        Path(args.save_grid).write_text(json.dumps({"grid": grid, "weeks": weeks}))

    today = dt.date.today()
    seed = int(today.strftime("%Y%m%d"))  # new walk each day, reproducible per day

    env = YearWalk(grid)
    optimal = env.optimal_return()
    snaps, curves = {}, {}
    for k, planning in (("q", 0), ("dyna", PLANNING_STEPS)):
        snaps[k], curves[k] = train(env, args.episodes, seed, planning)
    snaps["grpo"], curves["grpo"] = train_grpo(env, args.episodes, seed)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for theme in THEMES:
        svg = render(grid, weeks, snaps, curves, optimal, theme, today.isoformat())
        (out / f"rl-walk-{theme}.svg").write_text(svg, encoding="utf-8")
    for k in AGENTS:
        first = next((ep for ep, g in curves[k] if g == optimal), None)
        summary = ", ".join(f'ep {s["episode"]}: {s["return"]}' for s in snaps[k])
        print(f"{NAMES[k]:>10} | optimal {optimal} | first hit ep {first} | {summary}")


if __name__ == "__main__":
    main()
