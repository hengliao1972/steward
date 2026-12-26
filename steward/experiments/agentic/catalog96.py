"""Build the public v2 train catalog without opening any episode or evaluation data.

Inputs are reviewed task labels and scenario defaults plus the pinned RSI panel
and exclusion selectors. The instruction is a public label, never an episode goal
measurement. Strip it with case_for_port before putting a case into the queue.
The worker must still verify every selector against the actual split manifest.
"""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import tomllib

ROOT = Path(__file__).resolve().parent
STEWARD = Path(os.environ.get("STEWARD_SOURCE", ROOT.parents[1])).expanduser().resolve()
REVISION = "ee05797f17a333e95d53bdb9098a9567e33ee1fd11dd229ebb48395da41d5107"
# The v2.1 revision changes LIBERO-Plus test instances only. Both taxonomies
# have the same labels and train/validation indices for the three RSI groups.
TAXONOMY_DIGESTS = {
    REVISION: "c47394893243a036b885e468250269fd4e333d024251bf421352a855c37e273a",
    "207782ef6dfea93a21e2c78d451bb62110ade1214b9616d07e786af872f916b4":
        "26a5fcff6e826e9d640dbbdab8942ef1d80133365ce41c9cebf84460d63459eb",
}
SIZES = {"libero": 104, "robotwin": 32, "robocasa": 213}
FIELDS = ("benchmark", "index", "params", "body", "fixed")


def checked(path, digest):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected source revision in {path.name}")
    return raw


def case_for_port(row):
    return {field: row[field] for field in FIELDS}


def identity(row):
    group, p = row["benchmark"], row["params"]
    if group == "libero":
        return group, p["suite"], p["task-id"]
    return group, p["task"]


def panel(folder, role, count, digest):
    obj = json.loads(checked(folder / (role + "_v2.json"), digest))
    if (
        obj["manifestSha256"] != REVISION
        or obj["split"] != "train"
        or obj["splitVersion"] != "v2"
        or obj["role"] != role
        or len(obj["cases"]) != count
    ):
        raise ValueError("Unexpected panel revision")
    if len({identity(row) for row in obj["cases"]}) != count:
        raise ValueError("Duplicate panel identity")
    return obj["cases"]


def selectors(group, template, default):
    # The task labels select the template. Only published instance defaults apply.
    prefix, *parts = template.split("/")
    if prefix != group:
        raise ValueError("Unexpected template prefix")
    if group == "libero":
        suite, task_id = parts
        return {"suite": suite, "task-id": task_id}
    (task,) = parts
    if group == "robocasa":
        return {"task": task, "split": "pretrain"}
    fixed = {"task": task}
    if "key" in default["fixed"]:
        fixed["key"] = default["params"]["key"]
    return fixed


def load_taxonomy(tree=STEWARD):
    """Read the pinned task labels without changing the v2 episode selectors."""
    path = tree / "src/steward/world/scene_taxonomy.json"
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    taxonomy = json.loads(raw)
    if hashlib.sha256(raw).hexdigest() != TAXONOMY_DIGESTS.get(taxonomy["revision"]):
        raise ValueError(f"Unexpected source revision in {path.name}")
    return taxonomy


def build(tree=STEWARD, manifest=None):
    folder = ROOT
    taxonomy = load_taxonomy(tree)
    scenes = tomllib.loads(
        checked(
            tree / "config/examples/benchmark-scenes.toml",
            "c54777be431577b70c9b5f6dcb4ce66e974e6b997916be2df56bcde5846b5d4d",
        ).decode()
    )["scene"]
    train = panel(folder, "train", 48, "34bf436a7a4630c73cc7f010c76b5e48d5ae5483e5e1f53aa9c355586d73c422")
    reserved = panel(
        folder, "verifier_only", 12, "f58ce9b4c8dc23f8f10cad30bb1b1f1877a7c5d21e8d87752250675c131475ca"
    )
    sealed = {identity(row) for row in reserved}
    if sealed.intersection(map(identity, train)):
        raise ValueError("Training and reserved identities overlap")
    samples = {(r["benchmark"], r["index"]): r for r in train + reserved}
    raw = None
    if manifest is not None:
        payload = manifest.read_bytes()
        if hashlib.sha256(payload).hexdigest() != REVISION:
            raise ValueError("Unexpected v2 manifest")
        raw = json.loads(payload)["benchmarks"]
    rows, seen = [], set()
    for group, expected in SIZES.items():
        spec = scenes[group]
        entries = taxonomy["groups"][group]["train"]
        if len(entries) != expected or (raw is not None and len(raw[group]["train"]) != expected):
            raise ValueError("Train size mismatch")
        for index, (label_id, variant) in enumerate(entries):
            label = taxonomy["labels"][label_id]
            known = samples.get((group, index))
            fixed = selectors(group, label["template"], known or {"fixed": []})
            if raw is not None:
                fixed = raw[group]["train"][index]
            params = spec["params"] | fixed
            body = spec.get("suite_bodies", {}).get(params.get("suite"), spec["body"])
            row = dict(benchmark=group, index=index, params=params, body=body, fixed=sorted(fixed))
            key = identity(row)
            if (
                key in seen
                or variant != 0
                or "/".join(key) != label["template"]
                or (known is not None and known != row)
            ):
                raise ValueError(f"Mixed or duplicate selector in {group} train")
            seen.add(key)
            if key in sealed:
                continue
            instruction = label["description"].strip()
            if not instruction:
                raise ValueError("Missing public task description")
            rows.append(dict(row, instruction=instruction))
    public = {identity(row): case_for_port(row) for row in rows}
    if (
        len(public) != sum(SIZES.values()) - len(sealed)
        or public.keys() & sealed
        or any(public.get(identity(row)) != row for row in train)
        or Counter(r["benchmark"] for r in rows) != {g: n - 4 for g, n in SIZES.items()}
    ):
        raise ValueError("Public catalog failed partition or coverage checks")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steward", type=Path, default=STEWARD)
    parser.add_argument("--manifest", type=Path, help="Optional pinned config/benchmark-splits.v2.json")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rows = build(args.steward, args.manifest)
    dest = ROOT / "public_catalog.json"
    data = (json.dumps(rows, ensure_ascii=False, indent=2) + "\n").encode()
    if args.check:
        if dest.read_bytes() != data:
            raise SystemExit("Public catalog differs from rebuilt data")
    else:
        dest.write_bytes(data)
    print(
        len(rows),
        dict(Counter(r["benchmark"] for r in rows)),
        "train=48/48 excluded=12",
        hashlib.sha256(data).hexdigest(),
    )
