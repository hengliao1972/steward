"""Task checks over Steward's own kitchen model and contacts."""


import numpy as np


class ImportedKitchenGoal:
    """Check the fixed task's named fixtures and retain first coffee activation."""

    def __init__(self, goal: dict, sim):
        self.goal = goal
        self.sim = sim
        self.task = goal["task"]
        self.parameters = goal["parameters"]
        self.fixture = goal["fixture"]
        self.reset()

    def reset(self) -> None:
        """Forget device history and resolve geometry IDs after model replacement."""
        model = self.sim.model
        self.cup_at_start = None
        self.first_success = None
        if self.task == "LoadDishwasher":
            self.rack = self._body_geoms(self.fixture + "_rack1")
            self.dishes = {name: self._body_geoms(name + "_main") for name in ("dish0", "dish1")}
        elif self.task == "StoreLeftoversInBowl":
            self.bowl = self._body_geoms("bowl_main")
            self.bowl_pads = [{model.geom(f"gripper0_right_finger{i}_pad_collision").id} for i in (1, 2)]
            self.carry_start = None
            self.carry_contact_frames = 0
            self.carry_distance = 0.0
            self.food = {name: self._body_geoms(name + "_main") for name in ("chicken_drumstick", "vegetable")}
        elif self.task == "PrepareCoffee":
            self.buttons = {model.geom(name).id for name in self.parameters["buttons"]}
            if "liquid_sites" in self.parameters:
                self.liquid_sites = [model.site(name).id for name in self.parameters["liquid_sites"]]
            else:
                self.liquid_sites = [i for i in range(model.nsite)
                                     if model.site(i).name.startswith(self.fixture + "_coffee_liquid")]
            model.site_rgba[self.liquid_sites, 3] = 0.0
            self.fingers = {i for i in range(model.ngeom)
                            if model.geom(i).name.startswith("gripper0_right_")
                            and (model.geom_contype[i] or model.geom_conaffinity[i])}

    def _body_geoms(self, name: str) -> set[int]:
        body = self.sim.model.body(name)
        start = int(body.geomadr[0])
        return set(range(start, start + int(body.geomnum[0])))

    def _touch(self, first: set[int], second: set[int]) -> bool:
        return any((a in first and b in second) or (b in first and a in second)
                   for a, b in self.sim.data.contact.geom[:self.sim.data.ncon])

    def _fridge_shelf(self, bowl) -> bool:
        position = bowl.xpos
        corners = np.asarray(self.parameters["bowl_bounds"]) @ bowl.xmat.reshape(3, 3).T + position
        for shelf in self.parameters["fridge_shelves"]:
            if not shelf["min_z"] <= position[2] <= shelf["max_z"]:
                continue
            start, *ends = np.asarray(shelf["bounds"])
            vectors = ends - start
            projected = (corners - start) @ vectors.T
            if np.all(projected >= -0.05) and np.all(projected <= (vectors ** 2).sum(axis=1) + 0.05):
                return True
        return False

    def _cup_in_place(self, cup) -> bool:
        pour = self.sim.data.site(self.parameters["pour_site"]).xpos
        delta = cup.xpos - pour
        return bool(np.linalg.norm(delta[:2]) < 0.04 and abs(delta[2]) < 0.10)

    def checks(self) -> dict[str, bool]:
        data = self.sim.data
        if self.task == "LoadDishwasher":
            name = self.fixture + "_door_joint"
            lo, hi = self.sim.model.joint(name).range
            value = data.joint(name).qpos[0]
            opening = (hi - value if lo < 0 else value - lo) / (hi - lo)
            return {**{name + "-on-rack": self._touch(geoms, self.rack) for name, geoms in self.dishes.items()},
                    "door-closed": bool(opening <= 0.05)}
        tcp = data.site("gripper0_right_grip_site").xpos
        if self.task == "StoreLeftoversInBowl":
            bowl = data.body("bowl_main")
            inside = {name + "-in-bowl": self._touch(geoms, self.bowl)
                      and np.linalg.norm(data.body(name + "_main").xpos[:2] - bowl.xpos[:2])
                      < 0.7 * self.parameters["bowl_radius"] for name, geoms in self.food.items()}
            return {**inside, "bowl-in-fridge-shelf": self._fridge_shelf(bowl),
                    "gripper-clear": bool(np.linalg.norm(tcp - bowl.xpos) > 0.25)}
        cup = data.body("obj_main")
        return {"cup-in-place": self._cup_in_place(cup), "machine-started": self.cup_at_start is not None,
                "cup-in-place-at-start": self.cup_at_start is True,
                "gripper-clear-of-cup": bool(np.linalg.norm(tcp - cup.xpos) > 0.25),
                "gripper-clear-of-button": all(np.linalg.norm(tcp - data.geom(i).xpos) > 0.15 for i in self.buttons)}

    def sample(self) -> None:
        """Read the same post-control sample used to evaluate the source tasks."""
        if self.task == "PrepareCoffee" and self.cup_at_start is None and self._touch(self.fingers, self.buttons):
            self.cup_at_start = self._cup_in_place(self.sim.data.body("obj_main"))
            self.sim.model.site_rgba[self.liquid_sites, 3] = 1.0
        if self.task == "StoreLeftoversInBowl":
            if all(self._touch(pad, self.bowl) for pad in self.bowl_pads):
                base = self.sim.data.site("mobilebase0_center").xpos[:2]
                if self.carry_start is None:
                    self.carry_start = base.copy()
                self.carry_contact_frames += 1
                self.carry_distance = max(self.carry_distance, float(np.linalg.norm(base - self.carry_start)))
            else:
                self.carry_start = None
        if self.first_success is None and all(self.checks().values()):
            self.first_success = self.sim.step_count

    def report(self) -> dict:
        checks = self.checks()
        report = {"kind": "episode-checks", "complete": all(checks.values()), "failed": False,
                "checks": [{"id": key, "status": "met" if current else "pending"} for key, current in checks.items()],
                "satisfied": sum(bool(current) for current in checks.values()), "total": len(checks),
                "firstSuccessStep": self.first_success}
        if self.task == "StoreLeftoversInBowl":
            report["carry"] = {"gripperContactFrames": self.carry_contact_frames,
                               "maxContinuousBaseTravelM": self.carry_distance}
        return report
