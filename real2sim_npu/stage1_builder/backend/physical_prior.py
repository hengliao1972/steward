"""AR2S + PhysSpec-style Physical Prior module (material density, shell/thinness correction, VLM mass clamping)."""
from __future__ import annotations

from typing import Any
import trimesh

# Exact AR2S 7-category density table (kg/m^3) from ar2s/agents_physical_prior/material_classify.py
DENSITY_KG_PER_M3: dict[str, float] = {
    "ceramic": 2300.0,
    "glass":   2500.0,
    "plastic": 1200.0,
    "metal":   7800.0,
    "wood":    700.0,
    "paper":   700.0,
    "soft":    100.0,
}

FRICTION_BY_MATERIAL: dict[str, float] = {
    "ceramic": 0.55,
    "glass":   0.45,
    "plastic": 0.50,
    "metal":   0.35,
    "wood":    0.60,
    "paper":   0.55,
    "soft":    0.85,
}

HOLLOW_KEYWORDS = ("cup", "mug", "bowl", "pot", "pan", "bottle", "jar", "glass", "basket", "rack", "container", "box", "tray")
THIN_UTENSIL_KEYWORDS = ("spoon", "fork", "knife", "spatula", "chopstick", "plate", "lid", "card", "pen", "marker")

# Plausible everyday mass ranges (kg) used as PhysSpec-style sanity clamps when SAM3D over-thickens thin meshes
PLAUSIBLE_MASS_RANGES: dict[str, tuple[float, float]] = {
    "spoon": (0.025, 0.065),
    "fork": (0.025, 0.065),
    "knife": (0.015, 0.090),
    "cup": (0.030, 0.250),
    "mug": (0.180, 0.450),
    "bowl": (0.120, 0.500),
    "plate": (0.150, 0.600),
    "bottle": (0.040, 0.800),
    "marker": (0.010, 0.040),
    "battery": (0.015, 0.080),
}


def infer_material_from_text(text: str) -> str:
    t = text.lower()
    if any(k in t for k in ("plastic", "nylon", "silicone")):
        return "plastic"
    if any(k in t for k in ("metal", "steel", "silver", "iron", "aluminum", "spoon", "fork", "pan", "pot", "can")):
        return "metal"
    if any(k in t for k in ("ceramic", "porcelain", "mug", "plate", "bowl")):
        return "ceramic"
    if any(k in t for k in ("glass", "wine", "jar")):
        return "glass"
    if any(k in t for k in ("wood", "wooden", "cutting board")):
        return "wood"
    if any(k in t for k in ("paper", "cardboard", "carton", "tissue")):
        return "paper"
    if any(k in t for k in ("sponge", "cloth", "towel", "plush", "soft", "fabric")):
        return "soft"
    return "plastic"


def compute_physical_prior(
    mesh: trimesh.Trimesh,
    *,
    category_or_prompt: str,
    material: str | None = None,
    mass_range_kg: tuple[float, float] | list[float] | None = None,
) -> dict[str, Any]:
    mat = (material or infer_material_from_text(category_or_prompt)).lower()
    if mat not in DENSITY_KG_PER_M3:
        mat = "plastic"
    density = DENSITY_KG_PER_M3[mat]
    friction = FRICTION_BY_MATERIAL[mat]

    try:
        vol_m3 = abs(float(mesh.volume)) if mesh.is_watertight else abs(float(mesh.convex_hull.volume))
    except Exception:
        ext = mesh.extents
        vol_m3 = float(ext[0] * ext[1] * ext[2]) * 0.5

    low_txt = category_or_prompt.lower()
    ext = [float(x) for x in mesh.extents]
    aspect_thin = min(ext) / max(max(ext), 1e-6) < 0.20

    if any(k in low_txt for k in THIN_UTENSIL_KEYWORDS) or aspect_thin:
        # Thin/flat utensils are over-thickened by single-view 3D meshers -> shell factor 0.08
        fill_factor = 0.08
    elif any(k in low_txt for k in HOLLOW_KEYWORDS):
        fill_factor = 0.12
    else:
        fill_factor = 0.50

    raw_mass = vol_m3 * density * fill_factor

    # Cross-check against explicit VLM mass_range_kg or built-in plausible everyday bounds
    clamp_range = None
    if mass_range_kg is not None and len(mass_range_kg) == 2:
        clamp_range = (float(mass_range_kg[0]), float(mass_range_kg[1]))
    else:
        for kw, rng in PLAUSIBLE_MASS_RANGES.items():
            if kw in low_txt:
                clamp_range = rng
                break

    if clamp_range is not None:
        mass_kg = float(max(clamp_range[0], min(clamp_range[1], raw_mass)))
    else:
        mass_kg = float(max(0.015, min(10.0, raw_mass)))

    com = [float(x) for x in mesh.center_mass] if mesh.is_watertight else [0.0, 0.0, 0.5 * ext[2]]
    ixx = max(mass_kg * (ext[1] ** 2 + ext[2] ** 2) / 12.0, 1e-6)
    iyy = max(mass_kg * (ext[0] ** 2 + ext[2] ** 2) / 12.0, 1e-6)
    izz = max(mass_kg * (ext[0] ** 2 + ext[1] ** 2) / 12.0, 1e-6)
    return {
        "material": mat,
        "density_kg_m3": density,
        "volume_m3": round(vol_m3, 7),
        "fill_factor": fill_factor,
        "raw_mass_kg": round(raw_mass, 4),
        "clamped_to": list(clamp_range) if clamp_range else None,
        "mass_kg": round(mass_kg, 4),
        "friction": friction,
        "com": [round(c, 5) for c in com],
        "diagonal_inertia": [round(ixx, 8), round(iyy, 8), round(izz, 8)],
    }
