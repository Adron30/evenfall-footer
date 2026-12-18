"""Imprime medidas y caras de cada modelo de assets/ (para escalar bien en la escena)

Run: blender -b --python probe_assets.py
"""
import pathlib

import bpy
from mathutils import Vector

ASSET_FOLDER = pathlib.Path(__file__).resolve().parent / "assets"

for model_folder in sorted(ASSET_FOLDER.iterdir()):
    gltf_files = list(model_folder.glob("*.gltf"))
    if not gltf_files:
        continue
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(gltf_files[0]))
    imported = [item for item in set(bpy.data.objects) - before if item.type == "MESH"]
    bpy.context.view_layer.update()
    corners = [item.matrix_world @ Vector(corner) for item in imported for corner in item.bound_box]
    low = Vector([min(corner[axis] for corner in corners) for axis in range(3)])
    high = Vector([max(corner[axis] for corner in corners) for axis in range(3)])
    faces = sum(len(item.data.polygons) for item in imported)
    materials = sorted({slot.material.name for item in imported for slot in item.material_slots if slot.material})
    print(f"ASSET {model_folder.name}: size {tuple(round(value, 2) for value in high - low)} min {tuple(round(value, 2) for value in low)} faces {faces} objects {len(imported)} materials {materials}")
    for item in set(bpy.data.objects) - before:
        bpy.data.objects.remove(item, do_unlink=True)
