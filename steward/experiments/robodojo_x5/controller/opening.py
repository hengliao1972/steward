"""Recheck an apparent change in aperture width after transporting a rigid mug."""

import numpy as np

from .relations import unit
from .spatial_state import hand


class OpeningCheck:
    """Per-grasp, one-shot check outside the rack while the other wrist observes."""

    def __init__(self):
        self.reference = self.entry = self.first = None

    def remember(self, t, phase, selected):
        if len(selected) != 1 or selected[0].method != "wrist" or selected[0].view != t.arm:
            return
        if phase == "grasp":
            self.reference = selected[0], t.last, t.gap
        elif phase == "entry" and self.reference:
            self.entry = selected[0], t.last

    def confirm(self, b, t, phase, candidates):
        previous, self.first = self.first, None
        if phase not in ("observer", "observer-return") or self.entry is None:
            return None
        ref, start, gap = self.reference
        entry, step = self.entry
        if not (
            t.direct == step
            and 0 < step - start <= 45
            and 0 < b.step - step <= 40
            and abs(t.gap - gap) < 1
            and 16 < ref.width < 46
            and entry.width < 0.65 * ref.width
            and np.linalg.norm(entry.center - ref.center) <= 6
        ):
            return None
        wrist = [s for s in candidates if s.view == t.arm and s.method == "wrist"]
        if len(wrist) != 1:
            return None
        sample = wrist[0]
        H = hand(b, t.arm)
        # Geometry and colour from the same wrist can veto disagreement.
        # They are never two independent camera votes.
        if not (
            0 < sample.sigma <= 3
            and abs(sample.width - ref.width) <= 4
            and np.linalg.norm(sample.center - entry.center) <= 6
            and (H.world(sample.center) - t.hook["tip"]) @ unit(t.hook["axis"]) >= 25
            and any(
                s.view == t.arm
                and s.method == "geometry"
                and np.linalg.norm(s.center - sample.center) <= 3
                and abs(s.width - sample.width) <= 3
                for s in candidates
            )
            and not any(s.view != t.arm and s.sigma < 4 for s in candidates)
        ):
            return None
        if phase == "observer":
            self.first = sample, b.step, H, t.gap
            return None
        if not previous or t.mode != "lost":
            return None
        old, when, held, opening = previous
        if not (
            0 < b.step - when <= 20
            and np.linalg.norm(H.xyz - held.xyz) <= 1
            and np.linalg.norm(H.R - held.R) <= 0.025
            and abs(t.gap - opening) <= 0.5
            and np.linalg.norm(sample.center - old.center) <= 3
            and abs(sample.width - old.width) <= 3
        ):
            return None
        self.entry = None
        return sample, dict(
            steps=[start, step, when, b.step],
            widthsMM=[ref.width, entry.width, old.width, sample.width],
        )
