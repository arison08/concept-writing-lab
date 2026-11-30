"""Image-edit families: regenerate controlled pixel edits and the edited projection-input maps.

matched_phase_edit reproduces research/natural_orientation_phase_control.py exactly: the image is scaled to
[HEADROOM, 1 - HEADROOM], a luminance patch of radius RADIUS px around the cell centre is edited by matched aligned or
phase-shuffled horizontal/vertical components (shared RMS, no clipping), and one numpy generator seeded with the
frozen bootstrap seed is consumed once per unit in the saved row order. Units must therefore be measured in that
order (the source guarantees it; a --limit run uses a prefix).
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

RESEARCH = Path(__file__).resolve().parent.parent
if str(RESEARCH) not in sys.path:
    sys.path.insert(0, str(RESEARCH))

RGB = torch.tensor([0.2126, 0.7152, 0.0722])[:, None, None]


class MatchedPhaseEdit:
    name = "matched_phase_edit"

    def __init__(self, circ):
        import channel229_hinge_fresh as hinge
        from natural_orientation_attenuation import HEADROOM, RADIUS, spectral_design
        from natural_orientation_phase_control import ARMS, matched_edits
        from upstream_visual_tuning import extract
        self.circ, self.hinge = circ, hinge
        self.HEADROOM, self.RADIUS, self.ARMS = HEADROOM, RADIUS, ARMS
        self.matched_edits, self.extract = matched_edits, extract
        self.design = spectral_design()
        self.rng = np.random.default_rng(hinge.BOOT_SEED)
        self.calls = 0

    def base_state(self, coco, iid):
        raw = self.hinge.fb.image_tensor(self.circ.model, coco, iid)
        image = self.HEADROOM + (1 - 2 * self.HEADROOM) * raw
        x = self.extract(self.circ, image)
        return {"image_id": iid, "image": image, "x": x, "x_pad": F.pad(x, (1, 1, 1, 1)),
                "lum": (image * RGB).sum(0).numpy()}

    def donors(self, st, cell, arms):
        """Edited projection-input maps (zero-padded) for every requested arm at this cell.
        Consumes the generator exactly once, as the saved replay did."""
        r, c = cell
        R = self.RADIUS
        y, x = 16 * r + 8, 16 * c + 8
        ys, xs = slice(y - R, y + R), slice(x - R, x + R)
        edits = self.matched_edits(st["lum"][ys, xs], self.design, self.rng)
        self.calls += 1
        rms = float(np.sqrt(np.mean(edits ** 2, axis=(1, 2))).mean())
        out, range_err = {}, 0.0
        for name, spec in arms.items():
            edit = edits[self.ARMS.index(spec["edit_arm"])]
            changed = st["image"].clone()
            changed[:, ys, xs] += int(spec["sign"]) * torch.from_numpy(edit)
            range_err = max(range_err, -float(changed.min()), float(changed.max()) - 1.0)
            xe = self.extract(self.circ, changed)
            out[name] = {"x": xe, "x_pad": F.pad(xe, (1, 1, 1, 1))}
        return out, {"rms": rms, "range_error": range_err}


    def advance(self, st, cell):
        """Consume the generator for a unit that is not measured (other image group), keeping later edits exact."""
        r, c = cell
        R = self.RADIUS
        y, x = 16 * r + 8, 16 * c + 8
        self.matched_edits(st["lum"][y - R:y + R, x - R:x + R], self.design, self.rng)
        self.calls += 1


EDITS = {MatchedPhaseEdit.name: MatchedPhaseEdit}
