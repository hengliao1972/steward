"""Development-only event tracking and geometric predicates for CPU X5 tasks."""
from itertools import permutations

import numpy as np

from dojo_geometry import OPS, TOOLS, quat

norm = np.linalg.norm


def equation(values):
    a, op, b, _, *digits = values
    if not all(isinstance(v, int) for v in [a, b, *digits]):
        return False
    result = digits[0] if len(digits) == 1 else 10*digits[0]+digits[1]
    return {"+": a+b, "-": a-b, "x": a*b, "/": a/b if b else None}.get(op) == result


def xy(a, b):
    return norm((a-b)[:2])


def yaw(matrix):
    return np.arctan2(matrix[1, 0], matrix[0, 0])


def aligned(a, b, tolerance=.25):
    return np.trace(a.T @ b) >= 1+2*np.cos(tolerance)


class Goal:
    def __init__(self, task, items):
        self.task, self.items = task, items
        self.stage = 0
        self.invalid = False
        self.down = set()
        self.lifted = set()
        self.observed = set()
        self.angle = {}
        self.twist = {}
        self.hit_z = None
        self.previous = set()
        self.turn = 0
        self.swaps = []
        if task == "swap_blocks":
            mats = self.labels("mat")
            self.source = [min(mats, key=lambda m: xy(items[f"target{i}"].position, items[m].position))
                           for i in range(2)]
            self.spare, = set(mats)-set(self.source)
        if task == "press_by_number":
            self.sequence = [key for i in range(2) for key in [f"button{i}"]*items[f"num{i}"].index+["button2"]]
        if task == "cover_blocks":
            self.colors = ["red", "green", "blue"]
            self.order = sorted(self.colors, key=lambda k: items[k].position[0])
        if task == "imitate_sorting_sequence":
            self.order = sorted(range(5), key=lambda i: items[f"aim{i}"].position[0])
        if task == "make_kong":
            self.discard = min(range(4), key=lambda i: abs(items[f"mahjong{i+5}_0"].position[0]))

    def labels(self, prefix):
        return sorted(k for k in self.items if k.startswith(prefix))

    def p(self, k):
        return self.data.body(k).xpos

    def r(self, k):
        return self.data.body(k).xmat.reshape(3, 3)

    def center(self, k):
        return self.p(k) + self.r(k) @ self.items[k].center

    def local(self, point, k):
        return self.r(k).T @ (point-self.center(k))

    def raised(self, k):
        return self.p(k)[2]-self.items[k].position[2]

    def inside(self, k, bin_name):
        delta = self.local(self.center(k), bin_name)
        half = self.items[bin_name].half
        return np.all(np.abs(delta[:2]) < half[:2]) and -half[2] <= delta[2] <= half[2]+.01

    def above(self, k, base, radius=.024):
        a, b = self.center(k), self.center(base)
        gap = a[2]-b[2] - abs(self.r(k)[2]) @ self.items[k].half - abs(self.r(base)[2]) @ self.items[base].half
        return xy(a, b) < radius and abs(gap) < .015

    def joint(self, k):
        return self.data.joint(k).qpos[0]

    def move_support(self, k, pos, rotation=None):
        # Synthetic opponent only. Player bodies always remain under MuJoCo control.
        body = self.model.body(k)
        start = self.model.jnt_qposadr[body.jntadr[0]]
        self.data.qpos[start:start+3] = pos
        if rotation is not None:
            self.data.qpos[start+3:start+7] = np.fromstring(quat(rotation), sep=" ")
        dof = body.dofadr[0]
        self.data.qvel[dof:dof+6] = 0

    def cell(self, k):
        p = self.r("checkerboard").T @ (self.p(k)-self.p("checkerboard"))
        for idx, cell in enumerate(self.items["checkerboard"].supports()):
            if xy(p, cell) < .015 and 0 <= p[2] < .032:
                return idx
        return None

    def drive(self, cpu):
        self.data, self.model = cpu.data, cpu.model
        if "conveyor" in self.task:
            belt = self.data.joint("belt")
            belt.qpos[0] = 0.
            belt.qvel[0] = .115
        if self.task == "make_kong" and cpu.steps == 20 and not self.turn:
            self.move_support(f"mahjong{self.discard+5}_0", [0, -.045, .786], np.eye(3))
            self.turn = 1
        if self.task == "imitate_sorting_sequence" and self.turn < 5:
            phase = (cpu.steps-10)/30 - self.turn
            if phase >= 0:
                k = f"aim{self.order[self.turn]}"
                start = self.items[k].position
                end = self.center("basket1") + [(self.turn%3-1)*.085, (self.turn//3-.5)*.085, .05]
                self.move_support(k, start+(end-start)*phase+[0, 0, .17*np.sin(phase*np.pi)])
                if phase >= 1:
                    self.turn += 1
        if self.task == "play_tic_tac_toe" and self.turn < 4 and cpu.steps % 10 == 0:
            placed = [self.cell(k) for k in self.labels(("player_piece", "opponent_piece"))]
            cells = set(placed) - {None}
            if len(cells) == 2*self.turn+1 and sum(i is not None for i in placed[4:]) == self.turn+1:
                idx = next(i for i in (4, 0, 2, 6, 8, 1, 3, 5, 7) if i not in cells)
                cell = self.items["checkerboard"].supports()[idx]
                self.move_support(f"opponent_piece{self.turn}", self.p("checkerboard")+self.r("checkerboard") @ cell)
                self.turn += 1

    def press(self, k):
        if self.task == "press_by_number":
            if self.stage < len(self.sequence) and self.sequence[self.stage] == k:
                self.stage += 1
            else:
                self.invalid = True
        else:
            if not self.swaps:
                first = int(self.above("target1", self.spare))
                self.swaps = [(first, self.spare), (1-first, self.source[first]), (first, self.source[1-first])]
            if self.stage >= 3:
                self.invalid = True
                return
            obj, pad = self.swaps[self.stage]
            if f"target{obj}" in self.lifted and self.above(f"target{obj}", pad):
                self.stage += 1
                self.lifted.clear()
            else:
                self.invalid = True

    def observe(self, cpu):
        if self.task in {"press_by_number", "swap_blocks"}:
            for k in self.labels("target"):
                if self.raised(k) > .03:
                    self.lifted.add(k)
            for k in self.labels("button"):
                if self.joint(k) > .005:
                    self.down.add(k)
                if self.joint(k) < .0005 and k in self.down:
                    self.down.remove(k)
                    self.press(k)
        elif self.task == "play_Xylophone":
            z = self.p("mallet")[2]
            if self.hit_z is not None and z > self.hit_z+.025:
                self.hit_z = None
            hits = set()
            for contact in self.data.contact:
                a, b = [cpu.model.geom(i).name for i in contact.geom]
                if "mallet_tip" in (a, b):
                    hits.update(int(k[3:]) for k in (a, b) if k.startswith("key"))
            for i in hits-self.previous:
                if i == self.stage and self.hit_z is None:
                    self.stage += 1
                    self.hit_z = z
                elif i != self.stage-1:
                    self.invalid = True
            self.previous = hits
        elif self.task == "align_blocks":
            for contact in self.data.contact:
                pair = {cpu.model.body(cpu.model.geom(i).bodyid[0]).name for i in contact.geom}
                if "target" in pair:
                    self.observed.update(pair)
            self.invalid |= any(self.raised(k) > .01 for k in self.labels("cube"))
        elif self.task == "push_T":
            self.invalid |= self.raised("t") > .01
        elif self.task == "fasten_screws":
            for i in range(3):
                nut, bolt = f"nut{i}", f"bolt{i}"
                if xy(self.center(nut), self.p(bolt)) < .006 and self.center(nut)[2] < self.p(bolt)[2]+.055:
                    angle = yaw(self.r(nut))
                    diff = angle-self.angle.get(nut, angle)
                    self.twist[nut] = self.twist.get(nut, 0.) + np.arctan2(np.sin(diff), np.cos(diff))
                    self.angle[nut] = angle
                else:
                    self.angle.pop(nut, None)
                    self.twist.pop(nut, None)
        elif self.task == "make_toast" and self.joint("lever") > .033 and self.toast():
            self.stage = 1

    def toast(self):
        slots = set()
        for k in self.labels("bread_"):
            if k == "bread_shelf":
                continue
            x, y, z = self.local(self.center(k), "toaster")
            if abs(x)<.075 and .005<abs(y)<.065 and abs(z)<.052 and abs(self.r(k)[2, 2])<.2:
                slots.add(np.sign(y))
        return len(slots) == 2

    def complete(self, cpu):
        reached = self.evaluate()
        if self.invalid or not reached:
            return False
        if self.task in {"general_pickup", "insert_key", "match_and_pick_from_conveyor",
                         "pick_from_conveyor_by_image", "play_Xylophone", "make_kong"}:
            return True
        if self.task in {"play_tic_tac_toe", "play_stacking_toy"}:
            if not all(self.joint(s+"_joint7") > .8*cpu.scale[-1] for s in "LR"):
                return False
            if self.task == "play_tic_tac_toe":
                return True
        return all(cpu.at_origin(side) for side in "LR")

    def evaluate(self):
        p, r, c = self.p, self.r, self.center
        task = self.task
        if task in {"general_pickup", "match_and_pick_from_conveyor"}:
            target = "target" if task == "general_pickup" else "target1"
            return self.raised(target) > .1 and all(self.raised(k) < .05 for k in self.items
                                                  if k not in {target, "conveyor"})
        if task == "pick_from_conveyor_by_image":
            self.invalid |= self.raised("target") > .06 and self.raised("basket") < .08
            return (self.raised("basket") >= .08 and self.raised("target") >= .08 and r("basket")[2, 2] > .95
                    and self.inside("target", "basket"))
        if task == "push_T":
            return xy(c("t"), c("target_t")) < .012 and aligned(r("t"), r("target_t"), .16) and self.raised("t") > -.01
        if task == "swap_T":
            return all(norm(p(a)-self.items[b].position) < .016 and aligned(r(a), self.items[b].rotation)
                       for a, b in (("t0", "t1"), ("t1", "t0")))
        if task == "align_blocks":
            cubes = self.labels("cube")
            if not set(cubes) <= self.observed:
                return False
            points = np.array([p(k)[:2] for k in cubes])
            _, widths, axes = np.linalg.svd(points-points.mean(axis=0))
            return widths[-1] < .008 and all(max(abs(axes[0] @ r(k)[:2, :2])) > .98 for k in cubes)
        if task == "stack_blocks":
            a, b, d = sorted(self.labels("block_"), key=lambda k: p(k)[2])
            return self.above(b, a, self.items[a].half[0]) and self.above(d, b, self.items[b].half[0])
        if task == "stack_bowls":
            bowls = sorted(self.labels("bowl"), key=lambda k: c(k)[2])
            return (abs(self.raised(bowls[0])) < .01 and all(r(k)[2, 2] > .95 for k in bowls)
                    and all(xy(c(a), c(b)) < .04 and .005 < c(b)[2]-c(a)[2] < self.items[a].half[2]*2
                            for a, b in zip(bowls, bowls[1:])))
        if task == "sort_nesting_dolls_by_size":
            dolls = sorted(self.labels("doll"), key=lambda k: c(k)[0])
            return (np.ptp([c(k)[1] for k in dolls]) < .035 and all(r(k)[2, 2] > .94 for k in dolls)
                    and all(c(b)[0]-c(a)[0] > .03 and self.items[a].half[2] < self.items[b].half[2]
                            for a, b in zip(dolls, dolls[1:])))
        if task == "build_tower":
            return self.tower()
        if task == "arrange_largest_number":
            digits = sorted(self.labels("digit_"), key=lambda k: c(k)[0])
            values = [self.items[k].index % 10 for k in digits]
            return values == sorted(values, reverse=True) and all(
                self.above(k, mat) and aligned(r(k), np.eye(3), .7)
                for k, mat in zip(digits, sorted(self.labels("mat_"), key=lambda m: p(m)[0]), strict=True))
        if task == "solve_equation":
            return self.solved()
        if task == "press_by_number":
            return self.stage == len(self.sequence) and not self.down
        if task == "swap_blocks":
            return self.stage == 3 and self.above("target0", self.source[1]) and self.above("target1", self.source[0])
        if task == "cover_blocks":
            covered = {k for k in self.colors if any(xy(c(k), c(cup)) < .023 and r(cup)[2, 2] < -.90
                       and 0 < c(cup)[2]-c(k)[2] < .034 for cup in self.labels("cup"))}
            states = [set(self.order[:i]) for i in range(4)] + [set(self.colors[i:]) for i in range(1, 4)]
            if self.stage < 6 and covered == states[self.stage+1]:
                self.stage += 1
            self.invalid |= covered != states[self.stage] or any(norm(p(k)-self.items[k].position)>.018 for k in self.colors)
            return self.stage == 6
        if task.startswith("classify_objects"):
            choices = permutations(range(3)) if task == "classify_objects" else [(0, 1, 2)]
            return any(all(self.inside(k, f"basket{order[int(k[3])]}") for k in self.labels("cat")) for order in choices)
        if task == "pack_objects_into_box":
            return (r("box")[2, 2]>.95 and abs(r("box")[0, 1])>.93
                    and all(self.inside(k, "box") and (r(k) @ self.items[k].front)[0] < -.5
                            for k in ("car", "electric_toothbrush", "hammer", "shoe")))
        if task == "put_bottles_into_dustbin":
            return all(self.inside(k, "dustbin") and c(k)[2]+abs(r(k)[2]) @ self.items[k].half < .735
                       for k in self.labels("bottle"))
        if task == "fill_pen_holder":
            for k in self.labels("target"):
                tip = self.items[k].passive["functional"]["check"]["frame"][0][:3]
                x, y, z = self.local(p(k)+r(k) @ tip, "pen_holder")
                if np.hypot(x, y) > .035 or not -.063 <= z < 0:
                    return False
            return True
        if task == "fill_egg_holder":
            loaded = all(max(abs(self.local(c(k), "egg_holder")[:2])) < .044 and
                         .01 < p(k)[2]-p("egg_holder")[2] < .052 for k in self.labels("target"))
            if loaded and self.joint("carton") > -.8:
                self.stage = 1
            return loaded and self.stage and self.joint("carton") < -1.38
        if task == "organize_table":
            return all(self.above(k, base, .04) for k, base in (("mouse", "mousemat"), ("alarm", "drawer"),
                       ("garage", "cube_cushion"), ("keyboard", "frame")))
        if task == "store_tools_in_toolbox":
            slots = self.items["toolbox"].passive["functional"]
            return all(self.inside(k, "toolbox") and abs(r(k)[2, 1]) > .93 and
                       xy(self.local(c(k), "toolbox"), np.array(slots[k+"_slot"]["frame"][0][:3])) < .025
                       for k in TOOLS)
        if task == "sweep_blocks":
            return (p("broom_shovel")[0] < p("broom")[0] and r("broom_shovel")[2, 2] > .99
                    and abs(self.raised("broom_shovel")) < .01 and
                    all(self.inside(k, "broom_shovel") for k in self.labels(("cube_", "target_"))))
        if task == "make_toast":
            return self.stage == 1 and self.toast()
        if task == "fold_clothes":
            folded = min(self.joint("left"), self.joint("right")) > 2.55
            if folded and self.joint("hem") < .65:
                self.stage = 1
            return self.stage and folded and self.joint("hem") > 2.55
        if task == "store_laptop_and_headphones":
            hanging = xy(c("headset"), c("stand")) < .08 and c("headset")[2] > c("stand")[2]
            if hanging and self.joint("screen") > -1:
                self.stage = 1
            rack = "vertical_laptop_storage_rack"
            return (self.stage and hanging and self.joint("screen") < -1.37 and abs(r("laptop")[2, 2]) < .23
                    and xy(p("laptop"), c(rack)) < .045 and abs(p("laptop")[2]-c(rack)[2]) < .11)
        if task == "deposit_coin":
            if self.raised("coin0") > .08:
                self.stage = 1
            return self.stage and self.inside("coin0", "piggy_bank") and self.local(c("coin0"), "piggy_bank")[2] < 0
        if task == "hang_mugs":
            branches = set()
            for k in self.labels("mug"):
                center = c(k)+r(k)[:, 0]*(min(self.items[k].half[:2])+.015)
                x, y, z = self.local(center, "cup_holder")
                a = np.arctan2(y, x)*3/(2*np.pi)
                if abs(a-round(a)) > .13 or not .02 < np.hypot(x, y) < .108 or not .04 < z < .13:
                    return False
                branches.add(round(a)%3)
            return len(branches) == 3
        if task == "insert_key":
            rel = r("slot").T @ r("key")
            return (xy(p("key"), p("slot")) < .007 and .052 < p("key")[2]-p("slot")[2] < .082
                    and rel[2, 2] > .99 and abs(yaw(rel)+np.pi/3) < np.pi/6)
        if task == "plug_in_charger":
            tip = self.local(p("charger") - .017*r("charger")[:, 1], "socket")
            return (r("charger")[2, 1] > .98 and -.012 < tip[2] < -.004 and
                    any(xy(tip+self.items["socket"].center, pt) < .01 for pt in self.items["socket"].supports()))
        if task == "insert_tubes":
            slots = set()
            for k in self.labels("tube"):
                pt = self.local(c(k), "slot")
                if r(k)[2, 1] < .866 or not .028 < pt[2] < .065:
                    return False
                slots.update(i for i, slot in enumerate(self.items["slot"].supports()) if xy(pt, slot) < .015)
            return len(slots) == 3
        if task == "fasten_screws":
            return all(abs(self.twist.get(f"nut{i}", 0)) > .5 and r(f"nut{i}")[2, 2] > .94
                       and c(f"nut{i}")[2]-p(f"bolt{i}")[2] < .05 for i in range(3))
        if task == "play_stacking_toy":
            groups = {}
            for k in self.labels("block"):
                groups.setdefault(self.items[k].index, []).append(k)
            for group, pole in zip(sorted(groups.values(), key=len, reverse=True), self.items["stack_base"].supports(), strict=True):
                for level, k in enumerate(sorted(group, key=lambda k: c(k)[2])):
                    local = r("stack_base").T @ (c(k)-p("stack_base"))
                    if xy(local, pole) > .01 or abs(local[2]-(.014+level*.013)) > .009:
                        return False
            return True
        if task == "play_Xylophone":
            return self.stage == 8
        if task == "pour_balls_into_vase":
            return all(self.within_radius(c(k), "vase") for k in self.labels("sphere_"))
        if task in {"pour_by_language", "pour_liquid_into_cup"}:
            pairs = [("", "cup")] if task.endswith("_cup") else [(f"_{i}", f"bowl_{i}") for i in range(3)]
            counts = [sum(self.within_radius(p(f"drop{suffix}_{j}"), bowl) for j in range(9)) for suffix, bowl in pairs]
            if any(counts[self.stage+1:]):
                self.invalid = True
            if self.stage < len(counts) and counts[self.stage] >= 8:
                self.stage += 1
            return min(counts) >= 8
        if task == "imitate_sorting_sequence":
            if self.turn < 5:
                return False
            inside = {i for i in self.order if self.inside(f"t{i}", "basket0")}
            if inside == set(self.order[:self.stage+1]):
                self.stage = len(inside)
            return self.stage == 5 and len(inside) == 5
        if task == "make_kong":
            return self.turn and all(r(f"mahjong{i}_{j}")[2, 2 if i == self.discard else 1] > .88
                                     for i in range(5) for j in range(2 if i == 4 else 3))
        if task == "play_tic_tac_toe":
            cells = {self.cell(k) for k in self.labels(("player_piece", "opponent_piece"))}
            return self.turn == 4 and len(cells-{None}) == 9
        raise ValueError(f"Missing development predicate for {task}")

    def within_radius(self, point, k):
        x, y, z = self.local(point, k)
        h = self.items[k].half
        return np.hypot(x, y) < min(h[:2]) and abs(z) < h[2]

    def solved(self):
        values = []
        for i, mat in enumerate(self.labels("mat")):
            name = f"t{i}"
            if name not in self.items:
                choices = [k for k in self.labels(("num_", *OPS)) if self.above(k, mat, .018)
                           and aligned(self.r(k), np.eye(3), .78)]
                if len(choices) != 1:
                    return False
                name = choices[0]
            x = self.items[name]
            values.append(OPS.get(x.category, x.index % 10))
        return equation(values)

    def tower(self):
        pillars = sorted(("block1", "block2", "block5", "block6"), key=lambda k: self.p(k)[2])
        for board, pair in (("block0", pillars[:2]), ("block7", pillars[2:])):
            if not all(self.above(board, k, self.items[board].half[0]) for k in pair):
                return False
            offsets = [self.local(self.center(k), board) for k in pair]
            if offsets[0][0]*offsets[1][0] >= 0 or any(abs(o[1]) > .04 for o in offsets):
                return False
        return (all(self.above(k, "block0", .18) for k in pillars[2:]) and self.above("block3", "block7", .05)
                and self.above("block4", "block3", .04))
