import re

from .archive import read, saved


def samples(d):
    text = (
        (d.parent / "batch.log")
        .read_text()
        .split(d.name + " reset")[-1]
        .split(d.name + " horizon")[0]
    )
    stages = [
        (a, b, int(t))
        for a, b, t in re.findall(r"^(grasp|probe|lift|hold) (left|right) (\d+) ", text, re.M)
    ]
    mugs = read(d / "perception.json")["mugs"]
    jobs = sorted(
        [
            v["receipt"]
            for v in map(read, d.glob("?" * 32 + ".json"))
            if v["receipt"]["skill"] == "pick"
        ],
        key=lambda r: r["version"],
    )
    for r in jobs:
        a = r["params"]["arm"]
        m = mugs[r["plan"]["target"]]
        st = [v for v in stages if v[1] == a and v[2] > r["version"]][:6]
        if [v[0] for v in st] != ["grasp", "probe", "lift", "hold", "hold", "hold"]:
            continue
        obs = [saved(d, st[i][2]) for i in (0, 1, 2, 5)]
        yield a, m, obs
