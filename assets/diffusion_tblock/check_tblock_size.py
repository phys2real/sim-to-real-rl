#!/usr/bin/env python3
"""
OBJ size inspector

Given a .obj (or any mesh file trimesh can read), this script prints:
- Axis-aligned bounding box (AABB) mins, maxes, and extents along X, Y, Z
- Oriented bounding box (OBB) extents (principal axes)
- Surface area and volume (convex-hull fallback if needed)
- Vertex and face counts
- A best-guess for units (meters / centimeters / millimeters) based on size

Usage:
  python obj_bbox_info.py path/to/model.obj

Optional flags:
  --assume-units {m,cm,mm}  # Force a unit, skip heuristic
  --scale <s>               # Multiply coordinates by s before reporting
  --decimal <n>             # Rounding precision (default 6)

Notes on units:
OBJ files have no standard unit metadata. This script:
1) Scans comments for hints (e.g., 'units: mm').
2) Uses a heuristic on the largest extent:
      > 100 likely mm, 1–100 likely cm, 0.001–1 likely m.
You can override with --assume-units.
"""

import argparse
import math
import pathlib
import re
from typing import Optional, Tuple

import numpy as np
import trimesh


def read_unit_hint_from_obj(path: pathlib.Path) -> Optional[str]:
    unit_pattern = re.compile(r"units?\s*[:=]?\s*(mm|millimeter[s]?|cm|centimeter[s]?|m|meter[s]?)",
                              re.IGNORECASE)
    try:
        with open(path, 'r', errors='ignore') as f:
            head = f.read(20000)  # read first ~20 KB for comments
        m = unit_pattern.search(head)
        if m:
            raw = m.group(1).lower()
            if raw.startswith('mm') or raw.startswith('millimeter'):
                return 'mm'
            if raw.startswith('cm') or raw.startswith('centimeter'):
                return 'cm'
            if raw.startswith('m') or raw.startswith('meter'):
                return 'm'
    except Exception:
        pass
    return None


def guess_units_from_extent(max_extent_m: float) -> str:
    """Given a size measured in 'raw' model units, guess the most likely real-world unit.

    Heuristic thresholds (tune as needed):
      - If max_extent in (0.001, 1.5): meters
      - If max_extent in [1.5, 150]: centimeters
      - If max_extent >= 150: millimeters
      - If max_extent <= 0.001: meters (tiny models / normalized assets)
    """
    if max_extent_m <= 0:
        return 'm'
    if max_extent_m < 0.001:
        return 'm'
    if max_extent_m < 1.5:
        return 'm'
    if max_extent_m < 150:
        return 'cm'
    return 'mm'


def unit_scale_factor(units: str) -> float:
    """Return scale to convert from given units to meters."""
    units = units.lower()
    if units == 'm':
        return 1.0
    if units == 'cm':
        return 0.01
    if units == 'mm':
        return 0.001
    raise ValueError(f"Unknown units '{units}'")


def round_tuple(v: Tuple[float, float, float], ndigits: int) -> Tuple[float, float, float]:
    return tuple(round(float(x), ndigits) for x in v)


def main():
    ap = argparse.ArgumentParser(description='Report bounding-box dimensions and unit guess for an OBJ/mesh.')
    ap.add_argument('mesh_path', type=pathlib.Path, help='Path to .obj (or other mesh)')
    ap.add_argument('--assume-units', choices=['m', 'cm', 'mm'], default=None,
                    help='Force interpretation of coordinates in these units')
    ap.add_argument('--scale', type=float, default=None,
                    help='Multiply coordinates by this factor before computing sizes (applied before units)')
    ap.add_argument('--decimal', type=int, default=6, help='Decimal places in output')
    args = ap.parse_args()

    p: pathlib.Path = args.mesh_path
    if not p.exists():
        raise SystemExit(f"File not found: {p}")

    # Try to get a simple mesh; force process to ensure watertightness checks etc.
    scene_or_mesh = trimesh.load(p, force='mesh', process=True)
    if isinstance(scene_or_mesh, trimesh.Scene):
        # Combine geometry into a single mesh for unified bounds
        if len(scene_or_mesh.geometry) == 0:
            raise SystemExit('No geometry found in file.')
        mesh = trimesh.util.concatenate(tuple(scene_or_mesh.dump().geometry.values()))
    else:
        mesh = scene_or_mesh

    if not isinstance(mesh, trimesh.Trimesh):
        raise SystemExit('Loaded asset is not a Trimesh.')

    # Optional uniform scaling before unit handling
    vertices = mesh.vertices.copy()
    if args.scale is not None:
        vertices *= args.scale

    # Axis-aligned bounds
    mins = vertices.min(axis=0)
    maxs = vertices.max(axis=0)
    extents = maxs - mins
    max_extent_m = float(extents.max())

    # Oriented bounding box via PCA
    try:
        obb = trimesh.bounds.oriented_bounds(trimesh.Trimesh(vertices=vertices, faces=mesh.faces))
        obb_extents = np.sort(obb.primitive.extents)
    except Exception:
        obb_extents = None

    # Surface area and volume (fallback to convex hull if volume invalid)
    area = float(mesh.area) if mesh.area is not None else float('nan')
    try:
        volume = float(mesh.volume)
        if not math.isfinite(volume) or volume <= 0:
            raise ValueError
    except Exception:
        try:
            volume = float(mesh.convex_hull.volume)
        except Exception:
            volume = float('nan')

    # Unit handling
    unit_hint = read_unit_hint_from_obj(p)
    chosen_units = args.assume_units or unit_hint
    if chosen_units is None:
        # Heuristic guess from extents treated as meters
        chosen_units = guess_units_from_extent(max_extent_m)
        reason = 'heuristic-guess'
    else:
        reason = 'assumed' if args.assume_units else 'file-hint'

    to_m = unit_scale_factor(chosen_units)

    # Convert reported numbers to meters
    mins_m = mins * to_m
    maxs_m = maxs * to_m
    extents_m = extents * to_m
    max_extent_m = max_extent_m * to_m
    if obb_extents is not None:
        obb_extents_m = obb_extents * to_m
    else:
        obb_extents_m = None

    # Surface/volume to metric units
    area_m2 = area * (to_m ** 2)
    volume_m3 = volume * (to_m ** 3) if math.isfinite(volume) else float('nan')

    nd = args.decimal

    print(f"File: {p}")
    print(f"Vertices: {len(mesh.vertices):,}\tFaces: {len(mesh.faces):,}")
    print()
    print("Axis-aligned bounding box (meters):")
    print("  min (x,y,z):", round_tuple(tuple(mins_m), nd))
    print("  max (x,y,z):", round_tuple(tuple(maxs_m), nd))
    print("  size XYZ   :", round_tuple(tuple(extents_m), nd))
    print(f"  longest side: {round(float(max_extent_m), nd)} m")

    if obb_extents_m is not None:
        print("\nOriented bounding box extents (meters, sorted):",
              tuple(round(float(e), nd) for e in obb_extents_m))

    # Derived in other common units
    def as_cm(v):
        return tuple(round(float(x*100.0), nd) for x in v)

    def as_mm(v):
        return tuple(round(float(x*1000.0), nd) for x in v)

    print("\nAABB size in centimeters:", as_cm(extents_m))
    print("AABB size in millimeters:", as_mm(extents_m))

    print("\nSurface area:")
    print(f"  {round(area_m2, nd)} m^2\t|\t{round(area_m2*1e4, nd)} cm^2\t|\t{round(area_m2*1e6, nd)} mm^2")

    if math.isfinite(volume_m3):
        print("Volume:")
        print(f"  {round(volume_m3, nd)} m^3\t|\t{round(volume_m3*1e6, nd)} cm^3\t|\t{round(volume_m3*1e9, nd)} mm^3")
    else:
        print("Volume: unavailable (mesh non-watertight; convex-hull fallback also failed)")

    print("\nUnits:")
    if unit_hint and not args.assume_units:
        print(f"  Detected hint in file: '{unit_hint}' -> reporting in meters using that assumption.")
    elif args.assume_units:
        print(f"  Using user-specified assumption: '{args.assume_units}' -> reporting in meters.")
    else:
        print(f"  No metadata. Using heuristic guess: '{chosen_units}' -> reporting in meters.")


if __name__ == '__main__':
    main()
