"""MuJoCo interaction geometry for the CPU approximation of the saved X5 scenes."""
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from dojo_tasks import COLORS, describe, read_items

RGB = dict(red=".90 .12 .10", blue=".12 .31 .95", green=".08 .69 .23", yellow=".99 .88 .12",
           violet=".62 .20 .81", orange=".96 .45 .09", turquoise=".04 .79 .78", white=".93 .93 .93",
           brown=".47 .24 .10", black=".07 .08 .09", gray=".49 .53 .59")
TOOLS = ("hammer", "pliers", "tape_measure", "wrench")
OPS = {"plus": "+", "minus": "-", "multiplication": "x", "division": "/", "equal": "="}


def vector(a):
    return " ".join(map(str, a))


def quat(rotation):
    return vector(np.roll(Rotation.from_matrix(rotation).as_quat(), 1))


def geom(body, pos, half, color, kind="box", *, angle=(0, 0, 0), visual=False, name=None):
    attrs = dict(type=kind, pos=vector(pos), size=vector(half), rgba=RGB[color]+" 1")
    if any(angle):
        # Tilt in local coordinates before rotating a panel around the vessel.
        attrs["quat"] = vector(np.roll(Rotation.from_euler("xyz", angle).as_quat(), 1))
    if visual:
        attrs.update(contype="0", conaffinity="0", mass="0")
    if name:
        attrs["name"] = name
    ET.SubElement(body, "geom", **attrs)


def tray(body, center, half, color, *, open_side=False, bottom=.002):
    x, y, z = half
    geom(body, center + [0, 0, bottom-z], [x, y, bottom], color)
    for sign in (-1, 1):
        geom(body, center + [sign*(x-.002), 0, 0], [.002, y, z], color)
        if sign < 0 or not open_side:
            geom(body, center + [0, sign*(y-.002), 0], [x, .002, z], color)


def ring(body, center, radius, width, height, color, tilt=0.):
    for a in np.arange(16)*np.pi/8:
        geom(body, center + radius*np.array([np.cos(a), np.sin(a), 0]),
             [width, radius*.21, height], color, angle=(0, tilt, a))


def tile(body, item):
    c, h = item.center, item.half
    geom(body, c, h, "white")
    symbol = OPS.get(item.category, str(item.index % 10))
    segments = {"0":"abcdef", "1":"bc", "2":"abged", "3":"abgcd", "4":"fgbc",
                "5":"afgcd", "6":"afgecd", "7":"abc", "8":"abcdefg", "9":"afgbcd",
                "+":"gh", "-":"g", "x":"ij", "/":"i", "=":"kl"}
    for side in [-1, 1]:
        for seg in segments[symbol]:
            x, y, a = dict(a=(0,1,0), b=(1,.5,0), c=(1,-.5,0), d=(0,-1,0), e=(-1,-.5,0),
                           f=(-1,.5,0), g=(0,0,0), h=(0,0,1.57), i=(0,0,.8), j=(0,0,-.8),
                           k=(0,.3,0), l=(0,-.3,0))[seg]
            size = [.08*h[0], .32*h[1], .0003] if x else [.5*h[0], .07*h[1], .0003]
            geom(body, c+[x*h[0]*.5, y*h[1]*.67, side*(h[2]+.0003)], size, "black",
                 angle=(0, 0, a), visual=True)


def switch(body, name, pos, color, travel):
    part = ET.SubElement(body, "body", pos=vector(pos))
    ET.SubElement(part, "joint", type="slide", name=name, axis="0 0 -1", springref="0",
                  range=f"0 {travel}", stiffness="240", damping="4", armature=".01")
    geom(part, [0, 0, 0], [.018, .005], color, "cylinder")


def lid(body, name, width, length, height):
    part = ET.SubElement(body, "body", pos=vector([0, length/2, height]))
    ET.SubElement(part, "joint", type="hinge", name=name, axis="-1 0 0",
                  range="-1.57 .08", damping=".018", frictionloss=".035", armature=".001")
    geom(part, [0, 0, length/2], [width/2, .003, length/2], "gray")


def fixtures(body, item):
    c, h, cat, color = item.center, item.half, item.category, item.color
    if cat == "SpringButton":
        geom(body, [0, 0, .009], [.030, .009], "gray", "cylinder")
        switch(body, item.name, [0, 0, .027], "blue" if item.index == 3 else "red", .01)
    elif cat == "toaster":
        tray(body, np.zeros(3), [.093, .060, .065], "white")
        geom(body, [0, 0, 0], [.093, .007, .065], "gray")
        switch(body, "lever", [.115, 0, .052], "red", .065)
    elif cat == "egg_holder":
        tray(body, np.array([0, 0, .032]), [.048, .048, .032], "turquoise")
        lid(body, "carton", .096, .096, .067)
    elif cat == "laptop":
        geom(body, [0, 0, .005], [.09, .065, .005], "gray")
        lid(body, "screen", .18, .13, .014)
    elif cat == "factory_bolt":
        geom(body, [0, 0, .004], [.019, .004], color, "cylinder")
        geom(body, [0, 0, .027], [.006, .026], color, "cylinder")
    elif cat == "stack_base":
        geom(body, [0, 0, .004], [h[0], h[1], .004], "gray")
        for x, y, z in item.supports():
            geom(body, [x, y, z/2], [.005, z/2], "white", "cylinder")
    elif cat == "test_tube_slot":
        tray(body, c, h, "gray")
        for x in np.arange(-.09, .10, .036):
            geom(body, [x, 0, .016], [.0015, .046, .01], "white")
        geom(body, [0, 0, .016], [.10, .0015, .01], "white")
    elif cat == "piggy_bank":
        tray(body, c, h, color)
        for s in (-1, 1):
            geom(body, c+[s*(h[0]/2+.003), 0, h[2]], [h[0]/2-.003, h[1], .002], color)
            geom(body, c+[0, s*(h[1]/2+.01), h[2]], [.006, h[1]/2-.01, .002], color)
    elif cat == "vertical_coin_stand":
        for s in (-1, 1):
            geom(body, [0, s*.005, 0], [.016, .002, .008], "gray")
    elif cat == "key_slot":
        ring(body, c, .029, .017, .027, "gray")
        geom(body, [0, 0, .004], [.047, .004], "black", "cylinder")
        geom(body, [.032, 0, .056], [.01, .002, .001], "white", visual=True)
    elif cat == "socket":
        tray(body, c, h, "white")
        for x in (-.06, -.01, .026, .064):
            geom(body, [x, 0, .01], [.009, .016, .01], "gray")
    elif cat == "toolbox":
        tray(body, c, h, "gray")
        for i, name in enumerate(TOOLS):
            frame = item.passive["functional"][name+"_slot"]["frame"][0]
            geom(body, [*frame[:2], c[2]-h[2]+.005], [.022, .019, .001], COLORS[i], visual=True)
    elif cat == "cup_holder":
        geom(body, [0, 0, -h[2]+.005], [.080, .005], color, "cylinder")
        geom(body, [0, 0, 0], [.011, h[2]], color, "cylinder")
        for a in (0, 2*np.pi/3, 4*np.pi/3):
            geom(body, [.049*np.cos(a), .049*np.sin(a), .09], [.05, .005, .005], color, angle=(0, -.23, a))
    elif cat == "headset_stand":
        geom(body, [0, 0, 0], [.01, .01, h[2]], color)
        geom(body, [0, 0, h[2]-.01], [.04, .02, .01], color)
        geom(body, [0, 0, .007-h[2]], [h[0], h[1], .007], color)
    elif cat == "vertical_laptop_storage_rack":
        tray(body, c, h, color)
    elif cat == "bread_shelf":
        geom(body, c+[0, 0, -.007], [h[0], h[1], .004], color)
        for x in np.arange(-.06, .07, .025):
            geom(body, [x, 0, .013], [.001, .03, .015], color)
    elif cat == "xylophone":
        geom(body, c+[0, 0, -.006], [h[0], h[1], .005], "brown")
        for i in range(8):
            points = np.array(item.passive["functional"][f"bbox_{i}"]["frame"])[:, :3]
            geom(body, points.mean(axis=0), np.maximum(np.ptp(points, axis=0)/2, .003),
                 COLORS[i], name=f"key{i}")
    elif cat == "checkerboard":
        geom(body, c, h, "gray")
        for i, point in enumerate(item.supports()):
            geom(body, [*point[:2], c[2]+h[2]+.0005], [.034, .034, .0005],
                 "white" if i % 2 else "brown", visual=True)
    else:
        return False
    return True


def shape(body, item, task):
    cat, c, h, color = item.category, item.center, item.half, item.color
    if item.clutter:
        geom(body, c, h*.95, color)
    elif fixtures(body, item):
        return
    elif cat in {"number", "number_card", *OPS}:
        tile(body, item)
    elif cat in {"t", "t_cushion"}:
        geom(body, c+[0, h[1]*.65, 0], [h[0], h[1]*.35, h[2]], color)
        geom(body, c+[0, -h[1]*.35, 0], [.010, h[1]*.65, h[2]], color)
    elif cat in {"basket", "basket_grasp", "box", "dustbin", "pen_holder", "egg_basket", "broom_shovel"}:
        tray(body, c, h, color, open_side=cat == "broom_shovel", bottom=.0008 if cat == "broom_shovel" else .002)
        if cat == "basket_grasp":
            geom(body, c+[0, 0, h[2]], [.009, h[1], .009], color)
    elif cat in {"cup", "mug", "goblet", "vase", "bowl", "wine_bowl", "wine_bottle", "wuliangye"}:
        r = min(h[:2])
        taper = .35 if cat == "bowl" else 0
        geom(body, c+[0, 0, .002-h[2]], [r-.002-2*h[2]*taper, .002], color, "cylinder")
        ring(body, c, r-.002-h[2]*taper, .002, h[2], color, taper)
        if cat == "mug":
            for sign in (-1, 1):
                geom(body, c+[r+.014, 0, sign*h[2]*.69], [.018, .004, .004], color)
            geom(body, c+[r+.03, 0, 0], [.004, .004, h[2]*.72], color)
    elif cat in {"factory_nut", "stackingblocks"}:
        radius = min(h[:2])
        ring(body, c, (radius+.009)/2, (radius-.009)/2, h[2], color)
        if cat == "factory_nut":
            geom(body, c+[.013, 0, h[2]], [.003, .003, .0005], "white", visual=True)
    elif cat == "key":
        geom(body, [0, 0, 0], [.011, .005, .010], color)
        geom(body, [0, 0, -.030], [.006, .003, .022], color)
    elif cat == "charger":
        geom(body, [0, .029, 0], [.023, .024, .014], color)
        for z in [-.007, .007]:
            geom(body, [0, -.006, z], [.004, .011, .002], "gray")
    elif cat == "headset":
        for s in (-1, 1):
            geom(body, [s*h[0]*.85, 0, 0], [.009, .017, h[2]*.88], color)
            geom(body, [s*h[0]*.74, 0, -h[2]*.5], [.022, .034, .041], color)
        geom(body, [0, 0, h[2]*.88], [h[0]*.91, .014, .009], color)
    elif cat == "garage" and task == "organize_table":
        geom(body, c+[0, 0, -.07], [.034, .021], color, "cylinder")
        geom(body, c+[0, 0, .018], [.019, .071], color, "cylinder")
    elif cat == "mallet":
        geom(body, c, [.005, h[1], .005], "brown")
        geom(body, [0, .19, 0], [.013], "red", "sphere", name="mallet_tip")
    elif cat == "broom":
        geom(body, c, [.009, .009, h[2]], color)
        geom(body, c+[0, 0, .022-h[2]], [h[0], h[1], .022], color)
    elif cat in {"sphere", "egg"}:
        geom(body, c, h, color, "ellipsoid")
    elif cat in {"test_tube", "pen", "oil_pen"}:
        axis = h.argmax()
        angle = [(0, 1.5708, 0), (1.5708, 0, 0), (0, 0, 0)][axis]
        geom(body, c, [h.min()*.86, h.max()], color, "cylinder", angle=angle)
        tip = item.passive.get("functional", {}).get("check", {}).get("frame")
        end = tip[0][:3] if tip else c-np.eye(3)[axis]*h.max()*.93
        geom(body, end, [h.min()*.91, .005], "black", "cylinder", angle=angle)
    elif cat in {"coin", "chessman", "matryoshka_dolls", "bottle"}:
        geom(body, c, [min(h[:2]), h[2]], color, "cylinder")
    elif cat.startswith("Top_"):
        # Three passive folds with finite thickness. The torso remains free on the table.
        x, y = h[0]/3, h[1]/2
        geom(body, [0, y, 0], [x, y, .004], color)
        for name, pos, axis, offset, half in (
            ("left", [-x, y, .005], [0, 1, 0], [-x, 0, 0], [x, y*.48, .004]),
            ("right", [x, y, .010], [0, -1, 0], [x, 0, 0], [x, y*.48, .004]),
            ("hem", [0, 0, .015], [-1, 0, 0], [0, -y, 0], [x, y, .004]),
        ):
            panel = ET.SubElement(body, "body", pos=vector(pos))
            ET.SubElement(panel, "joint", name=name, type="hinge", axis=vector(axis), range="-.15 3.15",
                          damping=".003", armature=".0002")
            geom(panel, offset, half, "blue" if name == "hem" else "turquoise")
    else:
        geom(body, c, h, color)


def paint(task, items):
    for name, item in items.items():
        if item.clutter:
            continue
        if name in COLORS:
            item.color = name
        elif item.category in ("cube_cushion", "t_cushion"):
            item.color = "gray"
        elif item.category in ("t", "stackingblocks", "factory_nut", "factory_bolt", "chessman"):
            item.color = COLORS[item.index % 7]
        elif task == "build_tower":
            item.color = {2: "white", 3: "green"}.get(item.index, "brown")
        elif task == "store_tools_in_toolbox" and name in TOOLS:
            item.color = COLORS[TOOLS.index(name)]
        elif task == "imitate_sorting_sequence" and not name.startswith("basket"):
            item.color = COLORS[int(name[-1])]
        elif task == "make_kong":
            group = int(name.split("_")[0][7:]) % 5 if name.startswith("mahjong") else 5
            item.color = COLORS[group]
        elif "conveyor" in task and name.startswith(("object", "other", "target")):
            item.color = "red" if name.startswith("target") else COLORS[int(name[-1])+1]
        elif task == "stack_blocks":
            item.color = COLORS[int(name[-1])]


def populate(world, assets, layout, task):
    items = read_items(assets, layout)
    limit, instruction = describe(task, items)
    paint(task, items)
    fixed = {"cube_cushion", "t_cushion", "number_card", "factory_bolt", "SpringButton",
             "egg_holder", "dustbin", "toaster", "socket", "checkerboard", "photo", "bread_shelf",
             "vertical_coin_stand", "cup_holder", "monitor", "drawer", "laptop_stand"}
    for name, item in items.items():
        if name == "conveyor":
            # A slide joint prescribes surface velocity. The basket rests on a stationary dock.
            belt = ET.SubElement(world, "body", name="conveyor")
            ET.SubElement(belt, "joint", type="slide", axis="1 0 0", name="belt")
            geom(belt, [0, 0, .74], [2.25, .55, .025], "gray", name="belt")
            belt[-1].attrib.update(contype="8", conaffinity="0")
            geom(world, [0, 0, .74], [2.25, .55, .025], "gray", name="dock")
            world[-1].attrib.update(contype="2", conaffinity="0")
            continue
        if name == "photo":
            target = items["target"]
            geom(world, item.position, [.045, .004, .055], "white", visual=True)
            geom(world, item.position+[0, -.008, 0], target.half*.035/max(target.half), target.color, visual=True)
            continue
        body = ET.SubElement(world, "body", name=name, pos=vector(item.position), quat=quat(item.rotation))
        dynamic = item.mass > 0 and (item.clutter or item.category not in fixed)
        if dynamic:
            ET.SubElement(body, "freejoint")
            inertia = item.mass*(item.half @ item.half - item.half**2)/3
            ET.SubElement(body, "inertial", pos=vector(item.center), mass=str(item.mass),
                          diaginertia=vector(np.maximum(inertia, 1e-6)))
        shape(body, item, task)
        if "conveyor" in task:
            for part in body.findall("geom"):
                if part.get("contype") != "0":
                    part.set("conaffinity", "3" if name == "basket" else "9")
        if task == "pack_objects_into_box" and name in {"car", "electric_toothbrush", "hammer", "shoe"}:
            geom(body, item.center+item.front*item.half, [.008], "white", "sphere", visual=True)
    for entries in layout.get("Fluid", {}).values():
        for water in entries:
            suffix = water["label"].removeprefix("wine")
            bottle = items["bottle"+suffix]
            for i in range(9):
                offset = [.015*(i%3-1), .015*(i//3-1), .018-bottle.half[2]]
                pos = bottle.position + bottle.rotation @ (bottle.center+offset)
                drop = ET.SubElement(world, "body", name=f"drop{suffix}_{i}", pos=vector(pos))
                ET.SubElement(drop, "freejoint")
                geom(drop, [0, 0, 0], [.006], "turquoise", "sphere")
    return items, limit, instruction
