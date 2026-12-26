"""Pinned RoboDojo simulation names, 25 Hz action limits and CPU scene inputs."""
from dataclasses import dataclass
from functools import lru_cache
import json
import re

import numpy as np
from scipy.spatial.transform import Rotation


TASKS = {
    "align_blocks": (200, "Use the long ruler to push the three cubes into one straight row with matching orientations. Do not lift them."),
    "arrange_largest_number": (1050, "Arrange the digits on the pads to form the largest possible number from left to right."),
    "build_tower": (1050, "Stand two white supports under the large board and two more between it and the smaller board. Add the thin board and green cap."),
    "classify_objects": (1100, "Sort the objects by category, one category per basket. Matching colors denote matching categories."),
    "classify_objects_by_language": (1100, ""),
    "cover_blocks": (800, "Cover the cubes from left to right with inverted cups. Uncover red, then green, then blue without moving the cubes."),
    "deposit_coin": (300, "Remove the coin from its stand and drop it through the slot into the bank."),
    "fasten_screws": (1900, "Seat each nut on the bolt of the same color and twist it down."),
    "fill_egg_holder": (700, "Transfer the four eggs into the carton and close its lid."),
    "fill_pen_holder": (1100, "Stand all four pens in the pen holder, tips down."),
    "fold_clothes": (500, "Fold both sleeves inward across the shirt, then fold the hem up to the shoulders."),
    "general_pickup": (200, ""),
    "hang_mugs": (800, "Hang each mug by its handle on a separate branch of the rack."),
    "imitate_sorting_sequence": (1600, "Observe the demonstration. Put the matching objects into the other basket in the same order."),
    "insert_key": (300, "Insert the key into the lock and turn it clockwise by 60 degrees."),
    "insert_tubes": (500, "Insert the three tubes upright into separate holes in the rack."),
    "make_kong": (600, "Wait for the discard, then lay the three matching tiles face up. Leave the others standing."),
    "make_toast": (1400, "Put one slice of bread upright into each toaster slot, then press the lever down."),
    "match_and_pick_from_conveyor": (700, "Remember the first object. Lift only its matching copy at least 10 cm when it comes along the belt."),
    "organize_table": (1000, "Put the clock on the cabinet, the figurine on the pad, the mouse on the mouse mat and the keyboard in the frame."),
    "pack_objects_into_box": (1300, "Pack the car, hammer, toothbrush and shoe into the upright box. Point the marked ends to the left."),
    "pick_from_conveyor_by_image": (700, "Raise the basket 8 cm and keep it level. Pick the object matching the display and put it in the raised basket."),
    "play_Xylophone": (500, "Strike each key with the mallet head from left to right, raising it by over 2.5 cm between strikes."),
    "play_stacking_toy": (1200, "Stack each color group onto one peg. Use the longest peg for four pieces, then three, two and one."),
    "play_tic_tac_toe": (1100, "Play first and alternate turns with the opponent until every square has one piece. Open both grippers."),
    "plug_in_charger": (400, "Insert the charger prongs into the socket."),
    "pour_balls_into_vase": (600, "Pour every ball from the cup into the vase."),
    "pour_by_language": (800, ""),
    "pour_liquid_into_cup": (400, "Pour the contents of the bottle into the mug without spilling."),
    "press_by_number": (700, "Press the left red button as many times as its card shows, confirm with blue, then repeat for the right red button and confirm with blue."),
    "push_T": (600, "Slide the T onto the gray T outline, matching position and orientation without lifting."),
    "put_bottles_into_dustbin": (700, "Put all four bottles completely inside the dustbin."),
    "solve_equation": (300, "Fill the empty pad with the number or operator that makes the equation correct."),
    "sort_nesting_dolls_by_size": (1050, "Stand the dolls in a straight row from smallest on the left to largest on the right."),
    "stack_blocks": (550, "Stack all three blocks in one tower."),
    "stack_blocks_by_language": (400, ""),
    "stack_bowls": (800, "Nest the three bowls upright in a single stack."),
    "store_laptop_and_headphones": (800, "Hang the headphones on their stand, close the laptop and store it vertically in the rack."),
    "store_tools_in_toolbox": (900, "Lay the four tools flat in the matching colored recesses in the toolbox."),
    "swap_T": (400, "Exchange the positions and orientations of the two T blocks."),
    "swap_blocks": (700, "Swap the cubes using the empty pad. Lift by 3 cm for each move. Press and release the button after each of the three placements."),
    "sweep_blocks": (1000, "Use the brush to sweep all small targets into the dustpan. Keep the pan level and to the left of the brush."),
}
RANDOM = {
    "arrange_largest_number", "fold_clothes", "hang_mugs", "make_toast", "pack_objects_into_box",
    "pour_liquid_into_cup", "push_T", "sort_nesting_dolls_by_size", "stack_blocks", "stack_bowls",
    "store_laptop_and_headphones", "sweep_blocks",
}
CONFIGS = sorted(set(TASKS) | {name + "_random" for name in RANDOM})
COLORS = ("red", "blue", "green", "yellow", "violet", "orange", "turquoise", "white", "brown", "black")
BOTTLES = ("red", "turquoise", "violet")
BOWLS = ("black", "white", "brown")


@dataclass
class Item:
    name: str
    category: str
    index: int
    position: np.ndarray
    rotation: np.ndarray
    center: np.ndarray
    half: np.ndarray
    mass: float
    passive: dict
    color: str
    clutter: bool
    front: np.ndarray

    def supports(self):
        return [np.array(v["center"][0][:3]) for v in self.passive["support"].values()]


@lru_cache(maxsize=1024)
def metadata(path):
    return json.loads(path.read_bytes())


def object_records(assets, layout, *, include_stand=False):
    names = set()
    count = 0
    for kind in ("Rigid", "Geometry", "Articulation", "Garment", "Dynamic"):
        for category, entries in layout.get(kind, {}).items():
            if category == "camera_stand" and not include_stand:
                continue
            if not re.fullmatch(r"[A-Za-z0-9_-]+", category):
                raise ValueError(f"Invalid category {category}")
            for obj in entries:
                clutter = obj.get("type") == "cluttered"
                name = f"distractor_{count}" if clutter else obj["label"]
                if not name or name in names:
                    raise ValueError(f"Invalid or duplicate item {name}")
                index = int(obj["category_idx"])
                folder = "Clutter" if clutter else kind
                path = assets / "Object/RoboDojo" / folder / category / f"{index:05d}" / "metadata.json"
                names.add(name)
                count += int(category != "camera_stand")
                yield name, obj, path.parent


def read_items(assets, layout):
    items = {}
    for name, obj, folder in object_records(assets, layout):
        category = folder.parent.name
        index = int(obj["category_idx"])
        clutter = obj.get("type") == "cluttered"
        m = metadata(folder / "metadata.json")
        box = m["geometry"]["aligned_bbox"]
        scale = np.array(obj["scale"])
        vertices = np.array(box["vertices"])[:, :3] * scale
        half = np.maximum(np.ptp(vertices, axis=0) / 2, .00025)
        color = COLORS[sum(category.encode()) % 7]
        checkpoint = m.get("active", {}).get("functional", {}).get("checkpoint")
        front = np.array([-1., 0., 0.])
        if checkpoint:
            front = Rotation.from_quat(np.roll(checkpoint["frame"][0][3:7], -1)).apply(-front)
        items[name] = Item(name, category, index, np.array(obj["default_pos"]),
                           Rotation.from_quat(np.roll(obj["default_ori"], -1)).as_matrix(),
                           vertices.mean(axis=0), half, float(obj["physics"].get("mass", .1)),
                           m.get("passive", {}), color, clutter, front)
    return items


def describe(task, items):
    limit, instruction = TASKS[task]
    if task == "general_pickup":
        target = items["target"]
        target.color = next(c for c in COLORS if all(o == target.name or v.color != c for o, v in items.items()))
        instruction = f"Lift only the {target.color} {target.category.replace('_', ' ')} at least 10 cm."
    if task.startswith("classify_objects"):
        for name, item in items.items():
            if name.startswith("cat"):
                item.color = COLORS[int(name[3])]
        if task.endswith("_by_language"):
            groups = [items[f"cat{i}_0"] for i in range(3)]
            instruction = "Sort into the left, middle and right baskets respectively, " + ", ".join(
                f"{item.color} {item.category.replace('_', ' ')}" for item in groups) + "."
    if task == "pour_by_language":
        pairs = []
        for i in range(3):
            bottle, bowl = items[f"bottle_{i}"], items[f"bowl_{i}"]
            bottle.color, bowl.color = BOTTLES[bottle.index], BOWLS[bowl.index]
            pairs.append(f"{bottle.color} bottle into {bowl.color} bowl")
        instruction = "Pour in order, " + ", then ".join(pairs) + "."
    if task not in {"general_pickup", "insert_key", "match_and_pick_from_conveyor", "pick_from_conveyor_by_image",
                    "play_Xylophone", "play_tic_tac_toe", "make_kong"}:
        instruction += " Return both arms to their initial poses."
    return limit, instruction


if __name__ == "__main__":
    for name in CONFIGS:
        print(f"{name:42} {TASKS[name.removesuffix('_random')][0]:4} steps")
