"""Same-frame point grounding, SAM3 masks, and bounded visual review."""

import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np

from .point_geometry import (
    NoPoint,
    aligned,
    as_png,
    choose,
    coordinates,
    detail,
    exclude_view,
    extent,
    pair_view,
)

MODEL = "Qwen2.5-VL-7B-Instruct"
MAX_DECODES = 3
MAX_REQUESTS = 13


def _choice(text):
    """Ignore ambiguous comparisons, including answers naming both sides."""
    answer = text.strip().lower()
    match = re.match(
        r"^(?:the object on the )?(left|right)(?: \(\1\))?(?: side)?(?: looks more like\b|[.!]?$)",
        answer,
    )
    if not match:
        return None
    opposite = "right" if match[1] == "left" else "left"
    if re.search(r"\b" + opposite + r"\b", answer):
        return None
    return int(match[1] == "right")


def _strong(row):
    return row["quality"] >= 0.85 and row["candidates"][row["selected"]]["box_iou"] >= 0.7


def _compare(rgb, target, reviewed, ask, row):
    question = (
        f"Which object looks more like a {target}, the left one or the right one? "
        "Answer left or right."
    )
    a, b = [detail(rgb, mask, "cutout") for _, mask in reviewed]
    choices = []
    for order, (left, right) in enumerate(((a, b), (b, a))):
        side = _choice(ask(pair_view(left, right), question, f"compare-{order}"))
        winner = None if side is None else reviewed[side ^ order]
        row["feedback"][-1]["picked_round"] = None if winner is None else winner[0]["round"]
        choices.append(winner)
    first, second = choices
    if first is not None and first is second and _strong(first[0]):
        return first
    return None


def _direct(view, target, original, ask, box_question, row):
    canvas = view.shape[:2][::-1]
    prompts = (
        f"Point to the {target} in the image. Output the point coordinates in JSON format.",
        f"Point to the center of the {target}. Give just the pixel coordinates (x, y), or NONE if not visible.",
    )
    for i, prompt in enumerate(prompts):
        answer = ask(view, prompt, f"point-{i}")
        try:
            xy, point = coordinates(answer, canvas, original, plain=bool(i))
        except NoPoint as exc:
            row["feedback"][-1]["rejected"] = str(exc)
            if str(exc) == "target not visible":
                raise
            continue
        row["canvas_point"] = xy
        reply = ask(view, box_question, "box")
        try:
            box = extent(reply, canvas, original)
            if not (box[0] <= point[0] < box[2] and box[1] <= point[1] < box[3]):
                raise NoPoint("point outside target box")
        except NoPoint as exc:
            row["feedback"][-1]["rejected"] = str(exc)
            break
        return point, box
    return None


def infer(rgb, target, vision, sam, *, trace: Path | None = None, timeout=18.0):
    """Return a source-grid binary mask and full local evidence, including rejected candidates."""
    started = time.monotonic()
    height, width = rgb.shape[:2]
    original = (width, height)
    canvas = aligned(rgb)
    rounds = []
    evidence = dict(
        target=target, model=MODEL, original_wh=original, canvas_wh=canvas.shape[:2][::-1],
        rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(), rounds=rounds,
        source="abstain", review="abstain", vlm_calls=0, sam_calls=0,
    )
    blank = np.zeros((height, width), np.uint8)
    excluded = blank.copy()
    prior = None
    reviewed = []
    seen = set()
    box_question = f"Locate the {target}. Output only [x1,y1,x2,y2] in pixels."

    def save(name, image):
        if trace is not None:
            (trace / name).write_bytes(as_png(image))

    def check_time():
        if time.monotonic() - started >= timeout:
            raise NoPoint("feedback budget reached")

    def ask(view, question, kind):
        check_time()
        if evidence["vlm_calls"] >= MAX_REQUESTS:
            raise NoPoint("feedback budget reached")
        png = as_png(view)
        filename = f"r{len(rounds)}-{kind}.png"
        if trace is not None:
            (trace / filename).write_bytes(png)
        evidence["vlm_calls"] += 1
        reply = vision.identify(png, question)
        rounds[-1]["feedback"].append(dict(
            view=filename, view_sha256=hashlib.sha256(png).hexdigest(),
            question=question, answer=reply["answer"], seconds=reply["seconds"],
        ))
        return reply["answer"]

    def finish(reason, accepted=None):
        mask = blank
        if accepted is None:
            evidence["reason"] = reason
        else:
            winner, mask = accepted
            winner["decision"] = reason
            evidence.update(
                source="vlm_point_sam3", review=reason, accepted_round=winner["round"],
                point_xy=winner["point_xy"], box_xyxy=winner["box_xyxy"],
                selected=winner["selected"], quality=winner["quality"], area=winner["area"],
            )
        evidence.update(stop=reason, seconds=round(time.monotonic() - started, 4))
        if trace is not None:
            save("mask.png", mask)
            (trace / "evidence.json").write_text(
                json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
        return mask, evidence

    save("rgb.png", rgb)
    try:
        for number in range(1, MAX_DECODES + 1):
            row = dict(round=number, feedback=[])
            rounds.append(row)
            direct = _direct(canvas, target, original, ask, box_question, row) if number == 1 else None
            if direct is not None:
                row["origin"] = "direct_point"
                point, box = direct
            else:
                row["origin"] = "relocalize" if prior is not None else "box_recovery"
                view = exclude_view(rgb, excluded) if prior is not None else canvas
                answer = ask(view, box_question, "search")
                box = extent(answer, view.shape[:2][::-1], original)
                x0, y0, x1, y1 = box
                point = ((x0 + x1 - 1) // 2, (y0 + y1 - 1) // 2)
            row.update(point_xy=point, box_xyxy=box, negative_xy=prior)
            if excluded[point[1], point[0]] or box in seen:
                return finish("repeated rejected area")
            check_time()
            decoded = time.monotonic()
            evidence["sam_calls"] += 1
            masks, scores = sam.predict(rgb, point, box, negative=prior)
            row["decode_seconds"] = round(time.monotonic() - decoded, 4)
            stats, best = choose(masks, scores, blank.shape, point, box, excluded, prior)
            row.update(candidates=stats, selected=best)
            if trace is not None:
                for idx, candidate in enumerate(masks):
                    save(f"r{number}-candidate-{idx}.png", candidate.astype(np.uint8))
            if best is None:
                row["decision"] = "no eligible candidate"
                if direct is not None:
                    continue
                return finish("no eligible candidate")
            seen.add(box)
            mask = masks[best].astype(np.uint8)
            row.update(quality=stats[best]["quality"], area=stats[best]["area"])
            save(f"r{number}-mask.png", mask)
            votes = []
            for mode, question in (
                ("cutout", f"Does this image show a {target}? Answer yes or no."),
                ("raw", f"Is this a close up of a {target}? Yes or no."),
            ):
                answer = ask(detail(rgb, mask, mode), question, mode)
                vote = answer.strip().lower().rstrip(".!").strip()
                votes.append(vote if vote in ("yes", "no") else "unknown")
                row["feedback"][-1]["vote"] = votes[-1]
            row["votes"] = votes
            reviewed.append((row, mask))
            if votes.count("yes") == 2:
                return finish("confirmed", reviewed[-1])
            if votes.count("yes") == 1 and _strong(row):
                return finish("mixed", reviewed[-1])
            if votes != ["no", "no"]:
                row["decision"] = "uncertain"
                return finish("inconclusive review")
            row["decision"] = "reject"
            if len(reviewed) == 2 and any(_strong(record[0]) for record in reviewed):
                winner = _compare(rgb, target, reviewed, ask, row)
                if winner is not None:
                    return finish("relative", winner)
            excluded |= mask
            prior = point
        return finish("no verified target")
    except NoPoint as exc:
        return finish(str(exc))
