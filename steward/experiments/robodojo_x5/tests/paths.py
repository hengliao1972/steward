import numpy as np

from controller.clearance import shaft_samples

from .archive import read, saved


def plans(d):
    per = read(d / "perception.json")
    hooks = {name: {k: np.array(x) for k, x in z.items()} for name, z in per["hooks"].items()}
    env = shaft_samples(hooks.values())
    for r in sorted(map(read, d.glob("?" * 32 + ".json")), key=lambda r: r["receipt"]["version"]):
        if r["receipt"]["skill"] == "pick":
            g = r["path"]
            g["points"] = np.array(g["points"])
            continue
        p = r["receipt"]["params"]
        a = p["arm"]
        k = hooks[p["hook"]]
        m = {k: np.array(x) for k, x in per["mugs"][p["target"]].items()}
        s = min(
            int(f.name[-4:]) for f in d.glob("step-*") if int(f.name[-4:]) > r["receipt"]["version"]
        )
        b = saved(d, s)
        P = np.array(r["path"][1][1])
        yield b, p, a, m, g, k, P, env
