"""Measure, through the CALVIN port's own control path (CALVIN's IK on its absolute-pose action), which tool-down
(lift, reach) cells the arm actually holds: each cell is commanded from home and counts as held when the TCP
ends within 1 cm and 0.05 rad of it. Writes {headings, reach, lift, held[h][r][l]} as JSON.

usage: cv_reach_probe.py BASE JOBS JOB OUT.json
"""
import json
import os
import math
import sys

import numpy as np

import calvin_port as cv

base, jobs, job, out = sys.argv[1:5]
bot = cv.CalvinPort(base, jobs, job, os.environ.get("CV_PROBE_OUT", "cv_probe_run"), 0.0)
bot.max_steps = 10 ** 9
T0 = bot.tcp_root()


def tool_down(R):
    down = np.array([0.0, 0.0, -1.0])
    k = int(np.argmax(np.abs(R.T @ down)))
    s = 1.0 if (R[:, k] @ down) > 0 else -1.0
    j = (k + 1) % 3
    u = R[:, j].copy()
    u[2] = 0.0
    u /= np.linalg.norm(u)
    cols = [None, None, None]
    cols[k] = s * down
    cols[j] = u
    i = 3 - k - j
    cols[i] = np.cross(cols[(i + 1) % 3], cols[(i + 2) % 3])
    return np.stack(cols, axis=1)


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


TD = tool_down(T0[:3, :3])
headings = [0.0, 0.6]
reaches = [round(0.2 + 0.05 * i, 3) for i in range(11)]
lifts = [round(0.2 + 0.05 * i, 3) for i in range(15)]
home = T0.copy()
held = []
for h in headings:
    rows = []
    for r in reaches:
        row = []
        for z in lifts:
            bot.command({"tcp": home.tolist()})
            bot.wait_until(None, 2.0, 600)
            T = np.eye(4)
            T[:3, :3] = rz(h) @ TD
            T[:3, 3] = [r * math.cos(h), r * math.sin(h), z]
            bot.command({"tcp": T.tolist()})
            bot.wait_until(None, 4.0, 600)
            A = bot.tcp_root()
            dp = float(np.linalg.norm(A[:3, 3] - T[:3, 3]))
            dR = A[:3, :3].T @ T[:3, :3]
            da = float(math.acos(max(-1.0, min(1.0, (np.trace(dR) - 1.0) / 2.0))))
            row.append(bool(dp < 0.01 and da < 0.05))
        rows.append(row)
        print("h", h, "r", r, "".join("#" if x else "." for x in row), flush=True)
    held.append(rows)
json.dump({"headings": headings, "reach": reaches, "lift": lifts, "held": held,
           "rule": "TCP within 1 cm / 0.05 rad of the commanded tool-down cell after 4 s from home"}, open(out, "w"))
