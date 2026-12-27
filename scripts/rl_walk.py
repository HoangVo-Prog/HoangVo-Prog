"""A tiny RL agent that learns to walk through a GitHub contribution graph.

Environment
    The last year of contributions as a 7 x ~53 grid (rows = weekdays,
    columns = weeks). The agent starts on the first week and moves one week
    forward per step, choosing to go up, stay, or go down a weekday.
    Reward = contribution level (0-4) of the cell it steps on.
    An episode ends at the last week, so a path is a walk through the year.

Agent
    Tabular Q-learning with epsilon-greedy exploration. The exact optimum is
    computed with dynamic programming so the learning curve has a reference.

Output
    Animated SVGs (light + dark) that replay the agent's paths at several
    points in training, plus a learning curve.

Pure standard library, so the GitHub Action only needs Python.

Usage:
    python scripts/rl_walk.py --user HoangVo-Prog --out dist
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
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

# ---------------------------------------------------------------- data


def fetch_graphql(user: str, token: str) -> list[list[int | None]]:
    query = """
    query($login: String!) {
      user(login: $login) {
        contributionsCollection {
          contributionCalendar {
            weeks { contributionDays { weekday contributionLevel } }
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
    grid: list[list[int | None]] = [[None] * len(weeks) for _ in range(ROWS)]
    for c, week in enumerate(weeks):
        for day in week["contributionDays"]:
            grid[day["weekday"]][c] = LEVELS[day["contributionLevel"]]
    return grid


def fetch_html(user: str) -> list[list[int | None]]:
    req = urllib.request.Request(
        f"https://github.com/users/{user}/contributions",
        headers={"User-Agent": "rl-walk"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        html = r.read().decode()
    cells = {}
    for td in re.findall(r"<td[^>]*ContributionCalendar-day[^>]*>", html):
        pos = re.search(r'id="contribution-day-component-(\d+)-(\d+)"', td)
        lvl = re.search(r'data-level="(\d)"', td)
        if pos and lvl:
            cells[(int(pos[1]), int(pos[2]))] = int(lvl[1])
    if not cells:
        raise RuntimeError("could not parse contribution calendar")
    cols = max(c for _, c in cells) + 1
    return [[cells.get((r, c)) for c in range(cols)] for r in range(ROWS)]


def fetch(user: str) -> list[list[int | None]]:
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        try:
            return fetch_graphql(user, token)
        except Exception as e:  # fall back to the public page
            print(f"graphql failed ({e}); falling back to HTML")
    return fetch_html(user)


# ---------------------------------------------------------------- env


class YearWalk:
    def __init__(self, grid: list[list[int | None]], start_row: int = 3):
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


# ---------------------------------------------------------------- agent


def rollout(env: YearWalk, q, eps: float, rng: random.Random, learn: bool,
            alpha: float = 0.5) -> tuple[list[tuple[int, int]], int]:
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
        path.append(s2)
        ret += rew
        s = s2
    return path, ret


def train(env: YearWalk, episodes: int, seed: int):
    rng = random.Random(seed)
    q = {(r, c): [0.0] * len(ACTIONS) for r in range(ROWS) for c in range(env.cols)}
    # episodes (1-indexed) whose exploratory path we keep for the animation
    snap_at = sorted({1, episodes // 20, episodes // 5, episodes // 2})
    snaps, curve = [], []
    for ep in range(1, episodes + 1):
        eps = max(0.05, 1.0 - ep / (0.7 * episodes))
        path, ret = rollout(env, q, eps, rng, learn=True)
        if ep in snap_at:
            snaps.append({"episode": ep, "eps": eps, "path": path, "return": ret})
        if ep % max(1, episodes // 100) == 0 or ep == 1:
            _, g = rollout(env, q, 0.0, random.Random(0), learn=False)
            curve.append((ep, g))
    path, ret = rollout(env, q, 0.0, random.Random(0), learn=False)
    snaps.append({"episode": episodes, "eps": 0.0, "path": path, "return": ret, "greedy": True})
    return snaps, curve


# ---------------------------------------------------------------- render

THEMES = {
    "light": {
        "cells": ["#ebedf0", "#9be9a8", "#40c463", "#30a14e", "#216e39"],
        "path": "#e8590c",
        "text": "#57606a",
        "muted": "#d0d7de",
    },
    "dark": {
        "cells": ["#161b22", "#0e4429", "#006d32", "#26a641", "#39d353"],
        "path": "#ff8c42",
        "text": "#8b949e",
        "muted": "#30363d",
    },
}

CELL, GAP, PAD = 11, 3, 4
STEP = CELL + GAP
SLOT = 3.2  # seconds each snapshot is on screen


def render(grid, snaps, curve, optimal: int, theme: str, stamp: str) -> str:
    t = THEMES[theme]
    cols = len(grid[0])
    gw = cols * STEP - GAP
    gh = ROWS * STEP - GAP
    cy = PAD + gh + 26  # top of the learning-curve band
    ch = 34
    width = gw + 2 * PAD
    height = cy + ch + 20
    n = len(snaps)
    total = n * SLOT

    def center(r, c):
        return PAD + c * STEP + CELL / 2, PAD + r * STEP + CELL / 2

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" '
        f'font-size="11">',
        "<style>",
    ]

    css = []
    for i, snap in enumerate(snaps):
        pts = [center(r, c) for r, c in snap["path"]]
        length = sum(((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
                     for (x1, y1), (x2, y2) in zip(pts, pts[1:]))
        snap["_pts"], snap["_len"] = pts, length
        a = i / n * 100
        b = (i + 1) / n * 100
        draw = a + (b - a) * 0.55
        e = 0.01
        css.append(
            f"@keyframes v{i}{{0%{{opacity:0}}{a:.3f}%{{opacity:0}}{a + e:.3f}%{{opacity:1}}"
            f"{b - e:.3f}%{{opacity:1}}{b:.3f}%{{opacity:0}}100%{{opacity:0}}}}"
            f"@keyframes d{i}{{0%{{stroke-dashoffset:{length:.1f}}}{a:.3f}%{{stroke-dashoffset:{length:.1f}}}"
            f"{draw:.3f}%{{stroke-dashoffset:0}}100%{{stroke-dashoffset:0}}}}"
            f"@keyframes m{i}{{0%{{offset-distance:0%}}{a:.3f}%{{offset-distance:0%}}"
            f"{draw:.3f}%{{offset-distance:100%}}100%{{offset-distance:100%}}}}"
            f".v{i}{{opacity:0;animation:v{i} {total}s linear infinite}}"
            f".d{i}{{stroke-dasharray:{length:.1f};animation:d{i} {total}s linear infinite}}"
            f".m{i}{{offset-path:path('M{pts[0][0]:.1f} {pts[0][1]:.1f}"
            + "".join(f" L{x:.1f} {y:.1f}" for x, y in pts[1:])
            + f"');animation:m{i} {total}s linear infinite}}"
        )
    out.append("".join(css))
    out.append("</style>")

    # contribution grid
    for r in range(ROWS):
        for c in range(cols):
            lvl = grid[r][c]
            if lvl is None:
                continue
            x, y = PAD + c * STEP, PAD + r * STEP
            out.append(f'<rect x="{x}" y="{y}" width="{CELL}" height="{CELL}" rx="2" '
                       f'fill="{t["cells"][lvl]}"/>')

    # learning curve (greedy return vs episode)
    last_ep = curve[-1][0]
    lo = min(g for _, g in curve)
    hi = max(optimal, max(g for _, g in curve))
    span = max(1, hi - lo)

    def cxy(ep, g):
        return PAD + (ep - 1) / max(1, last_ep - 1) * gw, cy + ch - (g - lo) / span * ch

    oy = cxy(1, optimal)[1]
    out.append(f'<line x1="{PAD}" y1="{oy:.1f}" x2="{PAD + gw}" y2="{oy:.1f}" '
               f'stroke="{t["muted"]}" stroke-dasharray="3 3"/>')
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in (cxy(ep, g) for ep, g in curve))
    out.append(f'<polyline points="{line}" fill="none" stroke="{t["text"]}" stroke-width="1.2"/>')
    out.append(f'<text x="{PAD + gw}" y="{oy - 4:.1f}" text-anchor="end" fill="{t["text"]}" '
               f'font-size="10">optimal {optimal}</text>')
    out.append(f'<text x="{PAD}" y="{height - 4}" fill="{t["text"]}" font-size="10">'
               f'tabular Q-learning on my last year of commits · retrained {stamp}</text>')

    # animated snapshots
    for i, snap in enumerate(snaps):
        pts = snap["_pts"]
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        if snap.get("greedy"):
            label = f'greedy policy · return {snap["return"]} / {optimal}'
        else:
            label = (f'episode {snap["episode"]:>4} · ε={snap["eps"]:.2f} · '
                     f'return {snap["return"]}')
        mx, my = cxy(min(snap["episode"], last_ep), next(
            (g for ep, g in curve if ep >= snap["episode"]), curve[-1][1]))
        out.append(
            f'<g class="v{i}">'
            f'<polyline class="d{i}" points="{poly}" fill="none" stroke="{t["path"]}" '
            f'stroke-width="2" stroke-linejoin="round" stroke-linecap="round" opacity="0.9"/>'
            f'<circle class="m{i}" r="3.5" fill="{t["path"]}"/>'
            f'<text x="{PAD}" y="{PAD + gh + 16}" fill="{t["text"]}">{label}</text>'
            f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="3" fill="{t["path"]}"/>'
            f"</g>"
        )

    out.append("</svg>")
    return "\n".join(out)


# ---------------------------------------------------------------- main


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--user", default="HoangVo-Prog")
    p.add_argument("--out", default="dist")
    p.add_argument("--episodes", type=int, default=800)
    p.add_argument("--grid-json", help="use a saved grid instead of fetching")
    args = p.parse_args()

    grid = json.loads(Path(args.grid_json).read_text()) if args.grid_json else fetch(args.user)
    today = dt.date.today()
    seed = int(today.strftime("%Y%m%d"))  # new walk each day, reproducible per day

    env = YearWalk(grid)
    optimal = env.optimal_return()
    snaps, curve = train(env, args.episodes, seed)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for theme in THEMES:
        svg = render(grid, snaps, curve, optimal, theme, today.isoformat())
        (out / f"rl-walk-{theme}.svg").write_text(svg, encoding="utf-8")
    summary = ", ".join(f'ep {s["episode"]}: {s["return"]}' for s in snaps)
    print(f"optimal {optimal} | {summary}")


if __name__ == "__main__":
    main()
