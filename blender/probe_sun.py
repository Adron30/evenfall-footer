"""Comprueba la convención de sun_rotation del cielo de Blender 5.2: renderiza 4 vistas y mide el brillo

Run: blender -b --python probe_sun.py
"""
import math

import bpy
import numpy

SCRATCH = "/Users/marc/.hermes/cache/scratch/"
scene = bpy.context.scene
for default_object in list(scene.objects):
    bpy.data.objects.remove(default_object, do_unlink=True)
scene.render.engine = "CYCLES"
scene.cycles.samples = 2
scene.render.resolution_x, scene.render.resolution_y = 64, 64
world = bpy.data.worlds.new("probe")
scene.world = world
sky = world.node_tree.nodes.new("ShaderNodeTexSky")
sky.sky_type = "MULTIPLE_SCATTERING"
sky.sun_elevation = math.radians(5)
sky.sun_rotation = math.radians(90)
background = world.node_tree.nodes["Background"]
world.node_tree.links.new(sky.outputs["Color"], background.inputs["Color"])
camera_data = bpy.data.cameras.new("probe")
camera_data.angle = math.radians(90)
camera = bpy.data.objects.new("probe", camera_data)
scene.collection.objects.link(camera)
scene.camera = camera
scene.render.image_settings.file_format = "OPEN_EXR"
for heading_name, heading_degrees in (("+Y", 0), ("-X", 90), ("-Y", 180), ("+X", 270)):
    camera.rotation_euler = (math.radians(90), 0, math.radians(heading_degrees))
    scene.render.filepath = SCRATCH + f"probe_{heading_degrees}.exr"
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(scene.render.filepath)
    pixels = numpy.array(image.pixels[:]).reshape(64, 64, 4)
    print("VIEW", heading_name, "mean", round(float(pixels[32:, :, :3].mean()), 4), "max", round(float(pixels[..., :3].max()), 3))
