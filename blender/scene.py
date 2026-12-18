"""Escena 3D del observatorio en la colina (Evenfall): terreno, observatorio, camino con antorchas, río, abetos, hierba y cielo

Renderiza la misma cámara en varios estados de luz para la web 2.5D
Run: blender -b --python scene.py -- --state day|dusk|night|night_open|data|clay [--percent 25] [--samples 64] [--no-scatter]
"""
import argparse
import json
import math
import pathlib
import sys
import time
time_module = time

import bmesh
import bpy
import numpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Euler, Matrix, Vector

PROJECT_FOLDER = pathlib.Path(__file__).resolve().parent
ASSET_FOLDER = PROJECT_FOLDER / "assets"
RENDER_FOLDER = PROJECT_FOLDER / "renders"

RENDER_WIDTH_PIXELS, RENDER_HEIGHT_PIXELS = 2560, 1600
CAMERA_EYE_HEIGHT_METERS = 1.7
CAMERA_LENS_MILLIMETERS = 30
OBSERVATORY_SCREEN_POSITION = (0.66, 0.6)

VALLEY_FLOOR_METERS = -25.0
KNOLL_HEIGHT_METERS = 66.0
HILL_CENTER = (38.0, 104.0)
HILL_HEIGHT_METERS = 60.0
OBSERVATORY_TURN_DEGREES = 8.0

NEAR_GRID_X_METERS = (-380.0, 440.0)
NEAR_GRID_Y_METERS = (-40.0, 900.0)
NEAR_GRID_STEP_METERS = 1.25
FAR_GRID_X_METERS = (-10000.0, 10000.0)
FAR_GRID_Y_METERS = (-1500.0, 13000.0)
FAR_GRID_STEP_METERS = 30.0

PATH_CONTROL_POINTS = [(2.0, 2.0), (5.0, 14.0), (1.0, 28.0), (8.0, 42.0), (20.0, 54.0), (15.0, 68.0), (24.0, 80.0), (31.0, 88.0), (33.5, 94.0)]
PATH_HALF_WIDTH_METERS = 0.95
TORCH_SPACING_METERS = 13.0

HDRI_FOLDER = ASSET_FOLDER / "hdri"
# brightest pixel of each pure-sky HDRI, measured on the 16k file: (horizontal texture coordinate, elevation in degrees)
HDRI_SUN = {
    "kloofendal_48d_partly_cloudy_puresky": (0.595, 47.8),
    "table_mountain_1_puresky": (0.637, 12.7),
    "qwantani_night_puresky": (0.782, 84.0),
    "qwantani_sunset_puresky": (0.6, 6.0),
    "belfast_sunset_puresky": (0.604, 1.8),
}
HDRI_STATES = {
    "day": {"hdri": "kloofendal_48d_partly_cloudy_puresky", "sky_strength": 1.0},
    "dusk": {"hdri": "table_mountain_1_puresky", "sky_strength": 1.0},
    "night": {"hdri": "qwantani_night_puresky", "sky_strength": 0.05},
}

STATE_SETTINGS = {
    "day": {"sun_elevation": 34.0, "sun_rotation": 105.0, "sun_strength": 45.0, "sun_color": (1.0, 0.96, 0.9), "exposure": -3.35,
            "window_glow": 0.0, "torches": False, "dome_open": False, "haze_color": (0.58, 0.7, 0.88), "haze_amount": 0.24,
            "cloud_lit": (1.25, 1.22, 1.18), "cloud_shadow": (0.55, 0.6, 0.7), "cloud_cover": 0.46, "cloud_stretch": 1.6},
    "dusk": {"sun_elevation": 2.5, "sun_rotation": -40.0, "sun_strength": 4.0, "sun_color": (1.0, 0.48, 0.22), "exposure": -0.5,
             "window_glow": 5.0, "torches": False, "dome_open": False, "haze_color": (0.8, 0.5, 0.45), "haze_amount": 0.38,
             "cloud_lit": (1.6, 0.75, 0.55), "cloud_shadow": (0.32, 0.22, 0.34), "cloud_cover": 0.5, "cloud_stretch": 4.0},
    "night": {"sun_elevation": 34.0, "sun_rotation": 52.0, "sun_strength": 0.05, "sun_color": (0.62, 0.72, 1.0), "exposure": 1.6,
              "window_glow": 9.0, "torches": True, "dome_open": False, "haze_color": (0.05, 0.07, 0.14), "haze_amount": 0.55,
              "cloud_lit": (0.05, 0.06, 0.1), "cloud_shadow": (0.012, 0.015, 0.03), "cloud_cover": 0.62, "cloud_stretch": 3.0},
}
for state_name, hdri_settings in HDRI_STATES.items():
    STATE_SETTINGS[state_name].update(hdri_settings, sun_strength=0.0, sun_elevation=HDRI_SUN[hdri_settings["hdri"]][1])
STATE_SETTINGS["day"].update(exposure=0.0, haze_color=(0.62, 0.72, 0.86), haze_amount=0.2)
STATE_SETTINGS["dusk"].update(hdri="qwantani_sunset_puresky", sun_elevation=6.0, sun_rotation=-26.0, exposure=-1.1, sky_saturation=1.3, haze_color=(0.75, 0.55, 0.45), haze_amount=0.18)
STATE_SETTINGS["night"].update(sun_strength=0.08, exposure=0.3, haze_color=(0.02, 0.03, 0.065), haze_amount=0.35, sky_tint=(0.32, 0.5, 1.0), sky_strength=0.035)
STATE_SETTINGS["night_open"] = dict(STATE_SETTINGS["night"], dome_open=True)
STATE_SETTINGS["data"] = dict(STATE_SETTINGS["day"])
STATE_SETTINGS["timelapse"] = dict(STATE_SETTINGS["day"], dome_open=True, shutter=True, window_glow=1.0, torches=True)
STATE_SETTINGS["clay"] = dict(STATE_SETTINGS["day"])


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", default="clay", choices=sorted(STATE_SETTINGS))
    parser.add_argument("--percent", type=int, default=25)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--no-scatter", action="store_true")
    parser.add_argument("--output", default="")
    parser.add_argument("--border", default="", help="min_x,min_y,max_x,max_y in 0-1 from the top left")
    parser.add_argument("--sky", default="", help="override the HDRI name")
    parser.add_argument("--frames", type=int, default=60, help="time-lapse frame count, day (time 0) to night (time 2)")
    parser.add_argument("--only", default="", help="comma separated frame numbers to render (time-lapse)")
    parser.add_argument("--sun-rotation", type=float, default=None)
    arguments_after_separator = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    return parser.parse_args(arguments_after_separator)


ARGUMENTS = parse_arguments()
RENDER_ASPECT = RENDER_WIDTH_PIXELS / RENDER_HEIGHT_PIXELS
STATE = dict(STATE_SETTINGS[ARGUMENTS.state])
if ARGUMENTS.sky:
    STATE.update(hdri=ARGUMENTS.sky, sun_elevation=HDRI_SUN[ARGUMENTS.sky][1])
if ARGUMENTS.sun_rotation is not None:
    STATE["sun_rotation"] = ARGUMENTS.sun_rotation
started_seconds = time.time()


def log(message):
    print(f"[scene {time.time() - started_seconds:6.1f}s] {message}", flush=True)


# ---------------------------------------------------------------- noise and terrain shape

class GradientNoise:
    def __init__(self, seed):
        generator = numpy.random.default_rng(seed)
        self.permutation = numpy.concatenate([generator.permutation(256)] * 2)
        angles = generator.uniform(0, 2 * math.pi, 256)
        self.gradients = numpy.stack([numpy.cos(angles), numpy.sin(angles)], axis=1)

    def sample(self, x, y):
        cell_x, cell_y = numpy.floor(x).astype(numpy.int64), numpy.floor(y).astype(numpy.int64)
        offset_x, offset_y = x - cell_x, y - cell_y

        def corner(step_x, step_y):
            index = self.permutation[(self.permutation[(cell_x + step_x) & 255] + cell_y + step_y) & 255]
            gradient = self.gradients[index]
            return gradient[..., 0] * (offset_x - step_x) + gradient[..., 1] * (offset_y - step_y)

        fade_x = offset_x ** 3 * (offset_x * (offset_x * 6 - 15) + 10)
        fade_y = offset_y ** 3 * (offset_y * (offset_y * 6 - 15) + 10)
        bottom = corner(0, 0) + (corner(1, 0) - corner(0, 0)) * fade_x
        top = corner(0, 1) + (corner(1, 1) - corner(0, 1)) * fade_x
        return (bottom + (top - bottom) * fade_y) * 1.45

    def fbm(self, x, y, octaves, gain=0.5):
        total, amplitude, normalisation, frequency = 0.0, 1.0, 0.0, 1.0
        for octave in range(octaves):
            total = total + amplitude * self.sample(x * frequency + octave * 17.31, y * frequency - octave * 9.17)
            normalisation += amplitude
            amplitude *= gain
            frequency *= 2.03
        return total / normalisation


BASE_NOISE, SIDE_NOISE, RIDGE_NOISE, PEAK_NOISE, FOREST_NOISE, PATCH_NOISE = (GradientNoise(seed) for seed in (3, 11, 29, 41, 53, 67))


def smoothstep(edge_low, edge_high, value):
    ratio = numpy.clip((value - edge_low) / (edge_high - edge_low), 0.0, 1.0)
    return ratio * ratio * (3 - 2 * ratio)


def river_center_x(y):
    return -175.0 + 0.07 * y + 70.0 * numpy.sin(y / 300.0) + 30.0 * numpy.sin(y / 97.0 + 1.3)


def river_half_width(y):
    return 7.0 + 0.006 * numpy.clip(y, 0, None)


def plateau_weight(x, y):
    distance = numpy.hypot(x - HILL_CENTER[0], y - HILL_CENTER[1])
    return 1.0 - smoothstep(18.0, 34.0, distance)


def terrain_height(x, y):
    x = numpy.asarray(x, dtype=numpy.float64)
    y = numpy.asarray(y, dtype=numpy.float64)
    rolling = (3.0 * BASE_NOISE.fbm(x / 110.0, y / 110.0, 5) + 1.6 * BASE_NOISE.fbm(x / 23.0 + 5.0, y / 23.0, 4)
               + 0.45 * SIDE_NOISE.fbm(x / 6.5 + 3.0, y / 6.5 - 2.0, 3)) * (1.0 - plateau_weight(x, y))
    knoll = KNOLL_HEIGHT_METERS * numpy.exp(-(((x - 4.0) / 62.0) ** 2 + ((y + 34.0) / 46.0) ** 2) / 2)
    hill_shape = numpy.exp(-(((x - HILL_CENTER[0]) / 68.0) ** 2 + ((y - HILL_CENTER[1]) / 58.0) ** 2) / 2)
    hill = HILL_HEIGHT_METERS * numpy.minimum(hill_shape, 0.935) / 0.935
    river_distance = numpy.abs(x - river_center_x(y))
    channel_width = river_half_width(y) * 1.6
    channel = -5.0 * numpy.exp(-0.5 * (river_distance / channel_width) ** 2) * smoothstep(60.0, 180.0, y)
    valley_sides = smoothstep(90.0, 520.0, river_distance) * smoothstep(120.0, 600.0, y)
    side_hills = valley_sides * (45.0 + 70.0 * SIDE_NOISE.fbm(x / 420.0, y / 420.0, 4)) * smoothstep(-40.0, 80.0, x - river_center_x(y)) \
        + valley_sides * (30.0 + 55.0 * SIDE_NOISE.fbm(x / 380.0 + 7.0, y / 380.0, 4)) * (1.0 - smoothstep(-40.0, 80.0, x - river_center_x(y)))
    side_hills = numpy.clip(side_hills, 0.0, None)
    ridge_mask = smoothstep(1200.0, 3200.0, y) * smoothstep(150.0, 900.0, river_distance)
    ridges = ridge_mask * (95.0 + 130.0 * RIDGE_NOISE.fbm(x / 2600.0, y / 2600.0, 4))
    peaks = smoothstep(4200.0, 7500.0, y) * (200.0 + 240.0 * PEAK_NOISE.fbm(x / 4200.0, y / 4200.0, 3))
    return VALLEY_FLOOR_METERS + rolling + knoll + hill + channel + side_hills + numpy.clip(ridges, 0.0, None) + numpy.clip(peaks, 0.0, None)


def camera_orientation():
    """Yaw (positive = right) and pitch in degrees that put the observatory base at OBSERVATORY_SCREEN_POSITION"""
    camera_height = float(terrain_height(0.0, 0.0)) + CAMERA_EYE_HEIGHT_METERS
    target_height = float(terrain_height(HILL_CENTER[0], HILL_CENTER[1])) + 3.0
    horizontal_distance = math.hypot(HILL_CENTER[0], HILL_CENTER[1])
    half_width_tangent = 18.0 / CAMERA_LENS_MILLIMETERS
    half_height_tangent = half_width_tangent / RENDER_ASPECT
    bearing = math.degrees(math.atan2(HILL_CENTER[0], HILL_CENTER[1]))
    yaw = bearing - math.degrees(math.atan((2 * OBSERVATORY_SCREEN_POSITION[0] - 1) * half_width_tangent))
    elevation = math.degrees(math.atan2(target_height - camera_height, horizontal_distance))
    pitch = elevation - math.degrees(math.atan((1 - 2 * OBSERVATORY_SCREEN_POSITION[1]) * half_height_tangent))
    return yaw, pitch, camera_height


def catmull_rom_path(control_points, samples_per_segment=40):
    points = [control_points[0]] + list(control_points) + [control_points[-1]]
    path = []
    for index in range(1, len(points) - 2):
        p0, p1, p2, p3 = (numpy.array(points[index + offset]) for offset in (-1, 0, 1, 2))
        for step in range(samples_per_segment):
            t = step / samples_per_segment
            path.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    path.append(numpy.array(control_points[-1]))
    return numpy.array(path)


PATH_POINTS = catmull_rom_path(PATH_CONTROL_POINTS)
CAMERA_YAW_DEGREES, CAMERA_PITCH_DEGREES, CAMERA_HEIGHT_METERS = camera_orientation()


def distance_to_path(x, y):
    nearest = numpy.full(x.shape, 1e9)
    for start, end in zip(PATH_POINTS[:-1], PATH_POINTS[1:]):
        segment = end - start
        length_squared = max(float(segment @ segment), 1e-9)
        along = numpy.clip(((x - start[0]) * segment[0] + (y - start[1]) * segment[1]) / length_squared, 0.0, 1.0)
        nearest = numpy.minimum(nearest, numpy.hypot(x - (start[0] + along * segment[0]), y - (start[1] + along * segment[1])))
    return nearest


# ---------------------------------------------------------------- blender helpers

def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    return bpy.context.scene


def make_collection(name, parent=None, excluded=False):
    collection = bpy.data.collections.new(name)
    (parent or bpy.context.scene.collection).children.link(collection)
    if excluded:
        bpy.context.view_layer.layer_collection.children[name].exclude = True
    return collection


def link_object(item, collection):
    for existing in list(item.users_collection):
        existing.objects.unlink(item)
    collection.objects.link(item)


def mesh_object(name, vertices, faces, collection, smooth=True):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    if smooth:
        mesh.polygons.foreach_set("use_smooth", numpy.ones(len(mesh.polygons), dtype=bool))
    item = bpy.data.objects.new(name, mesh)
    collection.objects.link(item)
    return item


def grid_object(name, x_range, y_range, step, collection, height_adjust=None):
    xs = numpy.arange(x_range[0], x_range[1] + step * 0.5, step)
    ys = numpy.arange(y_range[0], y_range[1] + step * 0.5, step)
    grid_x, grid_y = numpy.meshgrid(xs, ys)
    heights = terrain_height(grid_x, grid_y)
    if height_adjust is not None:
        heights = height_adjust(grid_x, grid_y, heights)
    vertices = numpy.stack([grid_x.ravel(), grid_y.ravel(), heights.ravel()], axis=1)
    columns = len(xs)
    first = (numpy.arange(len(ys) - 1)[:, None] * columns + numpy.arange(columns - 1)[None, :]).ravel()
    faces = numpy.stack([first, first + 1, first + columns + 1, first + columns], axis=1)
    item = mesh_object(name, vertices.tolist(), faces.tolist(), collection)
    return item, grid_x.ravel(), grid_y.ravel(), heights.ravel()


def set_point_attribute(item, name, values):
    attribute = item.data.attributes.new(name, "FLOAT", "POINT")
    attribute.data.foreach_set("value", numpy.asarray(values, dtype=numpy.float32).ravel())


def new_material(name, pass_index=0):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    material.pass_index = pass_index
    return material


def principled_of(material):
    return next(node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED")


def load_image(path, non_color=False):
    image = bpy.data.images.load(str(path), check_existing=True)
    if non_color:
        image.colorspace_settings.name = "Non-Color"
    return image


def texture_files(texture_name):
    folder = ASSET_FOLDER / texture_name
    return {kind: next(folder.glob(f"*_{kind}_*")) for kind in ("diff", "nor_gl", "rough")}


def mix_color(tree, factor, color_a, color_b):
    mix = tree.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    connect_or_set(tree, mix.inputs[0], factor)
    connect_or_set(tree, mix.inputs[6], color_a)
    connect_or_set(tree, mix.inputs[7], color_b)
    return mix.outputs[2]


def connect_or_set(tree, socket, value):
    if hasattr(value, "is_output"):
        tree.links.new(value, socket)
    else:
        socket.default_value = value


def math_node(tree, operation, first, second=None):
    node = tree.nodes.new("ShaderNodeMath")
    node.operation = operation
    connect_or_set(tree, node.inputs[0], first)
    if second is not None:
        connect_or_set(tree, node.inputs[1], second)
    return node.outputs[0]


def map_range(tree, value, from_low, from_high, to_low=0.0, to_high=1.0, smooth=True):
    node = tree.nodes.new("ShaderNodeMapRange")
    node.interpolation_type = "SMOOTHSTEP" if smooth else "LINEAR"
    connect_or_set(tree, node.inputs["Value"], value)
    node.inputs["From Min"].default_value, node.inputs["From Max"].default_value = from_low, from_high
    node.inputs["To Min"].default_value, node.inputs["To Max"].default_value = to_low, to_high
    return node.outputs["Result"]


def noise_value(tree, vector, scale, detail=6.0, roughness=0.55):
    node = tree.nodes.new("ShaderNodeTexNoise")
    connect_or_set(tree, node.inputs["Vector"], vector)
    node.inputs["Scale"].default_value = scale
    node.inputs["Detail"].default_value = detail
    node.inputs["Roughness"].default_value = roughness
    return node.outputs["Fac"]


def scaled_coordinates(tree, scale_meters):
    coordinates = tree.nodes.new("ShaderNodeTexCoord")
    mapping = tree.nodes.new("ShaderNodeMapping")
    tree.links.new(coordinates.outputs["Object"], mapping.inputs["Vector"])
    mapping.inputs["Scale"].default_value = (1.0 / scale_meters,) * 3
    return mapping.outputs["Vector"]


def box_texture(tree, image, vector, blend=0.25):
    node = tree.nodes.new("ShaderNodeTexImage")
    node.image = image
    node.projection = "BOX"
    node.projection_blend = blend
    tree.links.new(vector, node.inputs["Vector"])
    return node


def textured_set(tree, texture_name, vector):
    files = texture_files(texture_name)
    color = box_texture(tree, load_image(files["diff"]), vector).outputs["Color"]
    roughness = box_texture(tree, load_image(files["rough"], True), vector).outputs["Color"]
    normal_color = box_texture(tree, load_image(files["nor_gl"], True), vector).outputs["Color"]
    return color, roughness, normal_color


def hue_saturation(tree, color, saturation=1.0, value=1.0, hue=0.5):
    node = tree.nodes.new("ShaderNodeHueSaturation")
    node.inputs["Hue"].default_value = hue
    node.inputs["Saturation"].default_value = saturation
    node.inputs["Value"].default_value = value
    tree.links.new(color, node.inputs["Color"])
    return node.outputs["Color"]


# ---------------------------------------------------------------- materials

def terrain_material(name):
    material = new_material(name, pass_index=1)
    tree = material.node_tree
    shader = principled_of(material)
    near_vector = scaled_coordinates(tree, 3.2)
    far_vector = scaled_coordinates(tree, 70.0)
    grass_color, grass_roughness, grass_normal = textured_set(tree, "sparse_grass", near_vector)
    trail_color, trail_roughness, trail_normal = textured_set(tree, "grass_path_2", scaled_coordinates(tree, 2.2))
    floor_color, floor_roughness, floor_normal = textured_set(tree, "forest_ground_04", scaled_coordinates(tree, 3.0))
    slope_color, slope_roughness, slope_normal = textured_set(tree, "rocky_terrain_02", scaled_coordinates(tree, 4.0))
    aerial_color, aerial_roughness, aerial_normal = textured_set(tree, "aerial_grass_rock", far_vector)
    camera_data = tree.nodes.new("ShaderNodeCameraData")
    far_blend = map_range(tree, camera_data.outputs["View Distance"], 140.0, 650.0)
    meadow_patches = map_range(tree, noise_value(tree, scaled_coordinates(tree, 14.0), 1.0, detail=5.0), 0.3, 0.7)
    dry_patches = map_range(tree, noise_value(tree, scaled_coordinates(tree, 38.0), 1.0, detail=6.0), 0.5, 0.75)
    meadow_tint = mix_color(tree, meadow_patches, (0.15, 0.2, 0.06, 1.0), (0.26, 0.27, 0.1, 1.0))
    meadow_tint = mix_color(tree, math_node(tree, "MULTIPLY", dry_patches, 0.7), meadow_tint, (0.36, 0.31, 0.16, 1.0))
    grass_color = mix_color(tree, 0.72, grass_color, meadow_tint)
    aerial_color = hue_saturation(tree, aerial_color, saturation=0.85, value=1.0, hue=0.5)
    ground_color = mix_color(tree, far_blend, grass_color, aerial_color)
    macro = noise_value(tree, scaled_coordinates(tree, 260.0), 1.0, detail=4.0)
    macro_tint = mix_color(tree, map_range(tree, macro, 0.35, 0.68), (0.62, 0.6, 0.46, 1.0), (1.0, 1.0, 1.0, 1.0))
    ground_color = mix_color(tree, 1.0, ground_color, macro_tint)
    ground_color.node.blend_type = "MULTIPLY"
    forest_attribute = tree.nodes.new("ShaderNodeAttribute")
    forest_attribute.attribute_name = "trees"
    floor_amount = map_range(tree, forest_attribute.outputs["Fac"], 0.08, 0.45)
    forest_shade = mix_color(tree, math_node(tree, "MULTIPLY", floor_amount, 0.9), ground_color, hue_saturation(tree, floor_color, saturation=0.9, value=0.7))
    geometry = tree.nodes.new("ShaderNodeNewGeometry")
    separate_normal = tree.nodes.new("ShaderNodeSeparateXYZ")
    tree.links.new(geometry.outputs["Normal"], separate_normal.inputs["Vector"])
    steepness = map_range(tree, separate_normal.outputs["Z"], 0.82, 0.62)
    rock_color = hue_saturation(tree, slope_color, saturation=0.7, value=0.85)
    sloped = mix_color(tree, steepness, forest_shade, rock_color)
    path_attribute = tree.nodes.new("ShaderNodeAttribute")
    path_attribute.attribute_name = "path"
    path_breakup = noise_value(tree, scaled_coordinates(tree, 1.6), 1.0, detail=5.0)
    path_factor = map_range(tree, math_node(tree, "ADD", path_attribute.outputs["Fac"], math_node(tree, "MULTIPLY", math_node(tree, "SUBTRACT", path_breakup, 0.5), 0.6)), 0.35, 0.7)
    final_color = mix_color(tree, path_factor, sloped, hue_saturation(tree, trail_color, saturation=0.9, value=0.55))
    tree.links.new(final_color, shader.inputs["Base Color"])
    roughness_mix = mix_color(tree, far_blend, grass_roughness, aerial_roughness)
    tree.links.new(roughness_mix, shader.inputs["Roughness"])
    normal_color = mix_color(tree, path_factor, mix_color(tree, far_blend, mix_color(tree, steepness, mix_color(tree, floor_amount, grass_normal, floor_normal), slope_normal), aerial_normal), trail_normal)
    normal_map = tree.nodes.new("ShaderNodeNormalMap")
    normal_map.inputs["Strength"].default_value = 0.8
    tree.links.new(normal_color, normal_map.inputs["Color"])
    tree.links.new(normal_map.outputs["Normal"], shader.inputs["Normal"])
    shader.inputs["Specular IOR Level"].default_value = 0.3
    return material


def plaster_material():
    material = new_material("plaster", pass_index=7)
    tree = material.node_tree
    shader = principled_of(material)
    color, roughness, normal_color = textured_set(tree, "white_plaster_rough_02", scaled_coordinates(tree, 2.2))
    tinted = mix_color(tree, 0.35, color, (0.85, 0.82, 0.75, 1.0))
    grime = map_range(tree, noise_value(tree, scaled_coordinates(tree, 1.8), 1.0, detail=8.0), 0.45, 0.75)
    world_position = tree.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
    streak_mapping = tree.nodes.new("ShaderNodeMapping")
    tree.links.new(world_position, streak_mapping.inputs["Vector"])
    streak_mapping.inputs["Scale"].default_value = (9.0, 9.0, 0.35)
    rain_streaks = map_range(tree, noise_value(tree, streak_mapping.outputs["Vector"], 1.0, detail=4.0, roughness=0.5), 0.5, 0.72)
    object_height = tree.nodes.new("ShaderNodeSeparateXYZ")
    tree.links.new(tree.nodes.new("ShaderNodeTexCoord").outputs["Object"], object_height.inputs["Vector"])
    ground_splash = map_range(tree, object_height.outputs["Z"], 1.1, 0.0)
    dirt = math_node(tree, "MAXIMUM", math_node(tree, "MULTIPLY", grime, 0.3), math_node(tree, "MAXIMUM", math_node(tree, "MULTIPLY", rain_streaks, 0.4), math_node(tree, "MULTIPLY", ground_splash, 0.55)))
    tree.links.new(mix_color(tree, dirt, tinted, (0.36, 0.33, 0.27, 1.0)), shader.inputs["Base Color"])
    tree.links.new(roughness, shader.inputs["Roughness"])
    normal_map = tree.nodes.new("ShaderNodeNormalMap")
    normal_map.inputs["Strength"].default_value = 0.6
    tree.links.new(normal_color, normal_map.inputs["Color"])
    tree.links.new(normal_map.outputs["Normal"], shader.inputs["Normal"])
    return material


def dome_material():
    """Painted steel dome: white paint over rusty panels, meridian and ring seams as dark bumped lines"""
    material = new_material("dome_metal", pass_index=8)
    tree = material.node_tree
    shader = principled_of(material)
    rust_color, rust_roughness, rust_normal = textured_set(tree, "rusty_painted_metal", scaled_coordinates(tree, 1.6))
    weathering = map_range(tree, noise_value(tree, scaled_coordinates(tree, 0.9), 1.0, detail=10.0), 0.4, 0.8)
    paint = mix_color(tree, math_node(tree, "MULTIPLY", weathering, 0.35), (0.78, 0.79, 0.78, 1.0), (0.5, 0.49, 0.46, 1.0))
    peeling = map_range(tree, noise_value(tree, scaled_coordinates(tree, 0.5), 1.0, detail=12.0, roughness=0.65), 0.66, 0.74)
    local = tree.nodes.new("ShaderNodeSeparateXYZ")
    tree.links.new(tree.nodes.new("ShaderNodeTexCoord").outputs["Object"], local.inputs["Vector"])
    meridian_angle = math_node(tree, "ARCTAN2", local.outputs["Y"], local.outputs["X"])
    meridian_phase = math_node(tree, "FRACT", math_node(tree, "MULTIPLY", meridian_angle, 32.0 / (2.0 * math.pi)))
    meridian_seam = map_range(tree, math_node(tree, "ABSOLUTE", math_node(tree, "SUBTRACT", meridian_phase, 0.5)), 0.47, 0.5)
    ring_phase = math_node(tree, "FRACT", math_node(tree, "MULTIPLY", local.outputs["Z"], 0.42))
    ring_seam = map_range(tree, math_node(tree, "ABSOLUTE", math_node(tree, "SUBTRACT", ring_phase, 0.5)), 0.46, 0.5)
    seams = math_node(tree, "MAXIMUM", meridian_seam, ring_seam)
    stained_seams = math_node(tree, "MAXIMUM", math_node(tree, "MULTIPLY", seams, 0.6), peeling)
    base = mix_color(tree, stained_seams, paint, hue_saturation(tree, rust_color, saturation=0.8, value=0.75))
    tree.links.new(base, shader.inputs["Base Color"])
    shader.inputs["Metallic"].default_value = 0.35
    tree.links.new(mix_color(tree, peeling, map_range(tree, weathering, 0.0, 1.0, 0.3, 0.5, smooth=False), rust_roughness), shader.inputs["Roughness"])
    bump = tree.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.35
    bump.inputs["Distance"].default_value = 0.02
    tree.links.new(seams, bump.inputs["Height"])
    rust_normal_map = tree.nodes.new("ShaderNodeNormalMap")
    tree.links.new(rust_normal, rust_normal_map.inputs["Color"])
    rust_normal_map.inputs["Strength"].default_value = 0.6
    tree.links.new(rust_normal_map.outputs["Normal"], bump.inputs["Normal"])
    tree.links.new(bump.outputs["Normal"], shader.inputs["Normal"])
    return material


def textured_material(name, texture_name, size_meters, tint=None, tint_amount=0.0, pass_index=7, normal_strength=0.8):
    material = new_material(name, pass_index)
    tree = material.node_tree
    shader = principled_of(material)
    color, roughness, normal_color = textured_set(tree, texture_name, scaled_coordinates(tree, size_meters))
    if tint is not None:
        color = mix_color(tree, tint_amount, color, (*tint, 1.0))
    tree.links.new(color, shader.inputs["Base Color"])
    tree.links.new(roughness, shader.inputs["Roughness"])
    normal_map = tree.nodes.new("ShaderNodeNormalMap")
    normal_map.inputs["Strength"].default_value = normal_strength
    tree.links.new(normal_color, normal_map.inputs["Color"])
    tree.links.new(normal_map.outputs["Normal"], shader.inputs["Normal"])
    return material


def simple_material(name, color, roughness=0.6, metallic=0.0, pass_index=7, emission_color=None, emission_strength=0.0):
    material = new_material(name, pass_index)
    shader = principled_of(material)
    shader.inputs["Base Color"].default_value = (*color, 1.0)
    shader.inputs["Roughness"].default_value = roughness
    shader.inputs["Metallic"].default_value = metallic
    if emission_color is not None:
        shader.inputs["Emission Color"].default_value = (*emission_color, 1.0)
        shader.inputs["Emission Strength"].default_value = emission_strength
    return material


def water_material():
    material = new_material("river_water", pass_index=6)
    tree = material.node_tree
    shader = principled_of(material)
    shader.inputs["Base Color"].default_value = (0.012, 0.022, 0.026, 1.0)
    shader.inputs["Roughness"].default_value = 0.035
    shader.inputs["Specular IOR Level"].default_value = 0.7
    ripples = noise_value(tree, scaled_coordinates(tree, 2.0), 1.0, detail=4.0)
    bump = tree.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.08
    tree.links.new(ripples, bump.inputs["Height"])
    tree.links.new(bump.outputs["Normal"], shader.inputs["Normal"])
    return material


# ---------------------------------------------------------------- scene parts

def build_terrain(collection):
    log("terrain: near grid")
    path_distance_cache = {}

    def flatten_path(grid_x, grid_y, heights):
        distance = distance_to_path(grid_x, grid_y)
        path_distance_cache["near"] = distance
        heights = heights - 0.35 * (1.0 - smoothstep(PATH_HALF_WIDTH_METERS, PATH_HALF_WIDTH_METERS + 2.0, distance))
        return heights

    near, near_x, near_y, near_z = grid_object("terrain_near", NEAR_GRID_X_METERS, NEAR_GRID_Y_METERS, NEAR_GRID_STEP_METERS, collection, flatten_path)
    path_distance = path_distance_cache["near"].ravel()
    path_weight = 1.0 - smoothstep(PATH_HALF_WIDTH_METERS - 0.4, PATH_HALF_WIDTH_METERS + 0.9, path_distance)
    set_point_attribute(near, "path", path_weight)
    river_distance = numpy.abs(near_x - river_center_x(near_y))
    observatory_distance = numpy.hypot(near_x - HILL_CENTER[0], near_y - HILL_CENTER[1])
    camera_distance = numpy.hypot(near_x, near_y)
    view_angle = numpy.degrees(numpy.arctan2(near_x, numpy.maximum(near_y, 0.1))) - CAMERA_YAW_DEGREES
    in_view = (numpy.abs(view_angle) < 42.0) & (near_y > -2.0)
    forest = smoothstep(0.02, 0.3, FOREST_NOISE.fbm(near_x / 140.0, near_y / 140.0, 4))
    behind_observatory = numpy.exp(-(((near_x - HILL_CENTER[0] - 14.0) / 26.0) ** 2 + ((near_y - HILL_CENTER[1] - 30.0) / 22.0) ** 2) / 2)
    hill_flanks = numpy.exp(-(((near_x - HILL_CENTER[0]) / 45.0) ** 2 + ((near_y - HILL_CENTER[1]) / 40.0) ** 2) / 2) * smoothstep(0.15, 0.45, numpy.abs(view_angle - math.degrees(math.atan2(HILL_CENTER[0], HILL_CENTER[1])) + CAMERA_YAW_DEGREES) / 30.0)
    tree_weight = numpy.maximum(numpy.maximum(forest, 0.9 * behind_observatory), 0.8 * hill_flanks) \
        * smoothstep(26.0, 34.0, observatory_distance) * smoothstep(5.0, 9.0, path_distance) \
        * smoothstep(river_half_width(near_y) + 3.0, river_half_width(near_y) + 10.0, river_distance) * smoothstep(55.0, 90.0, camera_distance)
    observatory_bearing = math.degrees(math.atan2(HILL_CENTER[0], HILL_CENTER[1])) - CAMERA_YAW_DEGREES
    in_front_of_observatory = camera_distance < math.hypot(*HILL_CENTER) + 6.0
    sightline_clear = 1.0 - (1.0 - smoothstep(11.0, 19.0, numpy.abs(view_angle - observatory_bearing))) * in_front_of_observatory
    tree_weight = tree_weight * sightline_clear
    set_point_attribute(near, "trees", tree_weight)
    patches = 0.55 + 0.45 * smoothstep(-0.3, 0.3, PATCH_NOISE.fbm(near_x / 9.0, near_y / 9.0, 3))
    grass_weight = in_view * (1.0 - path_weight) * patches * smoothstep(7.5, 9.0, observatory_distance) \
        * numpy.clip(1.0 - camera_distance / 230.0, 0.0, 1.0) ** 0.6 * smoothstep(river_half_width(near_y), river_half_width(near_y) + 4.0, river_distance)
    set_point_attribute(near, "grass", grass_weight)
    shrub_weight = in_view * smoothstep(0.0, 0.4, PATCH_NOISE.fbm(near_x / 22.0 + 4.0, near_y / 22.0, 3)) * smoothstep(2.6, 5.0, path_distance) \
        * smoothstep(11.0, 15.0, observatory_distance) * (camera_distance < 320.0)
    set_point_attribute(near, "shrubs", shrub_weight)
    rock_clusters = smoothstep(0.15, 0.5, PATCH_NOISE.fbm(near_x / 30.0 - 9.0, near_y / 30.0 + 2.0, 3))
    set_point_attribute(near, "rocks", in_view * smoothstep(2.6, 4.0, path_distance) * smoothstep(10.0, 14.0, observatory_distance) * (camera_distance < 260.0) * (0.25 + 2.5 * rock_clusters))
    set_point_attribute(near, "pebbles", in_view * (1.0 - smoothstep(PATH_HALF_WIDTH_METERS + 0.3, PATH_HALF_WIDTH_METERS + 1.6, path_distance)) * (camera_distance < 160.0))
    forest_edge = smoothstep(0.04, 0.25, tree_weight) * (1.0 - smoothstep(0.45, 0.85, tree_weight))
    open_ground = (1.0 - smoothstep(0.05, 0.2, tree_weight)) * smoothstep(6.0, 10.0, path_distance) * smoothstep(16.0, 22.0, observatory_distance) \
        * smoothstep(river_half_width(near_y) + 4.0, river_half_width(near_y) + 12.0, river_distance) * smoothstep(45.0, 70.0, camera_distance)
    set_point_attribute(near, "edge", in_view * forest_edge * smoothstep(3.0, 5.0, path_distance) * smoothstep(12.0, 16.0, observatory_distance))
    set_point_attribute(near, "broadleaf", in_view * numpy.maximum(0.5 * forest_edge, 0.25 * tree_weight) * smoothstep(55.0, 90.0, camera_distance))
    lone_tree_groves = smoothstep(0.25, 0.55, FOREST_NOISE.fbm(near_x / 45.0 + 11.0, near_y / 45.0 - 4.0, 3))
    set_point_attribute(near, "meadow_trees", in_view * open_ground * lone_tree_groves * sightline_clear)
    flower_patches = smoothstep(0.1, 0.45, PATCH_NOISE.fbm(near_x / 12.0 + 21.0, near_y / 12.0 - 3.0, 3))
    set_point_attribute(near, "flowers", grass_weight * flower_patches * (camera_distance < 150.0))
    set_point_attribute(near, "deadwood", in_view * forest_edge * smoothstep(4.0, 7.0, path_distance) * (camera_distance < 260.0))
    near.data.materials.append(terrain_material("terrain"))

    log("terrain: far grid")
    near_inside_x = (NEAR_GRID_X_METERS[0] + 40.0, NEAR_GRID_X_METERS[1] - 40.0)
    near_inside_y = (NEAR_GRID_Y_METERS[0] + 40.0, NEAR_GRID_Y_METERS[1] - 40.0)

    def sink_under_near(grid_x, grid_y, heights):
        inside = (grid_x > near_inside_x[0]) & (grid_x < near_inside_x[1]) & (grid_y > near_inside_y[0]) & (grid_y < near_inside_y[1])
        return heights - 6.0 * inside

    far, far_x, far_y, far_z = grid_object("terrain_far", FAR_GRID_X_METERS, FAR_GRID_Y_METERS, FAR_GRID_STEP_METERS, collection, sink_under_near)
    far_river_distance = numpy.abs(far_x - river_center_x(far_y))
    far_forest = smoothstep(-0.05, 0.3, FOREST_NOISE.fbm(far_x / 650.0, far_y / 650.0, 4)) * (far_z < 380.0) \
        * smoothstep(river_half_width(far_y) + 20.0, river_half_width(far_y) + 70.0, far_river_distance) \
        * ((far_y > NEAR_GRID_Y_METERS[1] - 20.0) | (numpy.abs(far_x - 30.0) > 400.0))
    far_view_angle = numpy.degrees(numpy.arctan2(far_x, numpy.maximum(far_y, 1.0))) - CAMERA_YAW_DEGREES
    far_in_view = (numpy.abs(far_view_angle) < 45.0) & (far_y > 0.0) & (far_y < 9000.0)
    set_point_attribute(far, "trees", far_forest * far_in_view)
    set_point_attribute(far, "path", numpy.zeros_like(far_x))
    far.data.materials.append(near.data.materials[0])
    return near, far


def build_river(collection):
    ys = numpy.arange(110.0, 12000.0, 6.0)
    centers = river_center_x(ys)
    widths = river_half_width(ys) * 1.5
    water_level = VALLEY_FLOOR_METERS - 3.2
    vertices = []
    for y, center, half_width in zip(ys, centers, widths):
        vertices.append((center - half_width, y, water_level))
        vertices.append((center + half_width, y, water_level))
    faces = [(index * 2, index * 2 + 1, index * 2 + 3, index * 2 + 2) for index in range(len(ys) - 1)]
    river = mesh_object("river", vertices, faces, collection)
    river.data.materials.append(water_material())
    return river


def add_primitive(kind, collection, material, **options):
    if kind == "cylinder":
        bpy.ops.mesh.primitive_cylinder_add(**options)
    elif kind == "cube":
        bpy.ops.mesh.primitive_cube_add(**options)
    elif kind == "sphere":
        bpy.ops.mesh.primitive_uv_sphere_add(**options)
    elif kind == "ico":
        bpy.ops.mesh.primitive_ico_sphere_add(**options)
    item = bpy.context.object
    link_object(item, collection)
    if material is not None:
        item.data.materials.append(material)
    return item


def build_observatory(collection):
    base_height = float(terrain_height(HILL_CENTER[0], HILL_CENTER[1]))
    root = bpy.data.objects.new("observatory", None)
    collection.objects.link(root)
    camera_direction = math.atan2(-HILL_CENTER[0], -HILL_CENTER[1])
    root.location = (HILL_CENTER[0], HILL_CENTER[1], base_height - 0.25)
    root.rotation_euler = (0.0, 0.0, -(math.pi + camera_direction) + math.radians(OBSERVATORY_TURN_DEGREES))
    plaster = plaster_material()
    stone = textured_material("stone_plinth", "stone_wall_04", 2.0)
    concrete = textured_material("concrete", "concrete_moss", 2.5, tint=(0.5, 0.48, 0.44), tint_amount=0.2)
    trim = simple_material("trim", (0.2, 0.19, 0.18), roughness=0.5)
    frames = simple_material("window_frames", (0.12, 0.08, 0.06), roughness=0.55)
    glass_glow = simple_material("window_glow", (0.05, 0.04, 0.03), roughness=0.15, emission_color=(1.0, 0.6, 0.28), emission_strength=STATE["window_glow"])
    interior = simple_material("dome_interior", (0.16, 0.14, 0.12), roughness=0.8)
    telescope_paint = simple_material("telescope", (0.86, 0.86, 0.84), roughness=0.3, metallic=0.2)
    dome_paint = dome_material()
    pieces = []
    drum_center = (3.6, 1.0)
    drum_radius, drum_height = 4.6, 5.2
    pieces.append(add_primitive("cylinder", collection, stone, vertices=64, radius=drum_radius + 0.25, depth=1.0, location=(*drum_center, 0.2)))
    pieces.append(add_primitive("cylinder", collection, plaster, vertices=96, radius=drum_radius, depth=drum_height, location=(*drum_center, drum_height / 2 + 0.6)))
    pieces.append(add_primitive("cylinder", collection, trim, vertices=96, radius=drum_radius + 0.22, depth=0.32, location=(*drum_center, drum_height + 0.62)))
    dome_radius = drum_radius + 0.1
    dome_base_z = drum_height + 0.78
    bpy.ops.mesh.primitive_uv_sphere_add(segments=160, ring_count=80, radius=dome_radius, location=(*drum_center, dome_base_z))
    dome = bpy.context.object
    link_object(dome, collection)
    dome.name = "dome"
    slit_half_width = 0.95
    slit_direction = math.radians(-18.0)
    mesh = dome.data
    dome_mesh = bmesh.new()
    dome_mesh.from_mesh(mesh)
    dome_mesh.faces.index_update()
    doomed = []
    slit_faces = []
    for face in dome_mesh.faces:
        center = face.calc_center_median()
        if center.z < -0.02:
            doomed.append(face)
            continue
        across = center.x * math.cos(slit_direction) + center.y * math.sin(slit_direction)
        toward = -center.x * math.sin(slit_direction) + center.y * math.cos(slit_direction)
        in_slit = abs(across) < slit_half_width and toward < 1.2 and center.z > dome_radius * 0.22
        if in_slit and STATE["dome_open"]:
            doomed.append(face)
            slit_faces.append(face)
    if STATE.get("shutter"):
        shutter_mesh = bmesh.new()
        shutter_mesh.from_mesh(mesh)
        shutter_mesh.faces.ensure_lookup_table()
        slit_indices = {face.index for face in slit_faces}
        bmesh.ops.delete(shutter_mesh, geom=[face for face in shutter_mesh.faces if face.index not in slit_indices], context="FACES")
        shutter_data = bpy.data.meshes.new("dome_shutter")
        shutter_mesh.to_mesh(shutter_data)
        shutter_mesh.free()
        shutter_data.transform(Matrix.Scale(1.012, 4))
        shutter_data.polygons.foreach_set("use_smooth", numpy.ones(len(shutter_data.polygons), dtype=bool))
        shutter = bpy.data.objects.new("dome_shutter", shutter_data)
        collection.objects.link(shutter)
        shutter.location = (*drum_center, dome_base_z)
        shutter.rotation_mode = "AXIS_ANGLE"
        shutter.rotation_axis_angle = (0.0, math.cos(slit_direction), math.sin(slit_direction), 0.0)
        shutter_data.materials.append(dome_paint)
        shutter_data.materials.append(interior)
        shutter_thickness = shutter.modifiers.new("thickness", "SOLIDIFY")
        shutter_thickness.thickness = 0.14
        shutter_thickness.material_offset = 1
        shutter.parent = root
    bmesh.ops.delete(dome_mesh, geom=doomed, context="FACES")
    dome_mesh.to_mesh(mesh)
    dome_mesh.free()
    mesh.polygons.foreach_set("use_smooth", numpy.ones(len(mesh.polygons), dtype=bool))
    dome.data.materials.append(dome_paint)
    dome.data.materials.append(interior)
    solidify = dome.modifiers.new("thickness", "SOLIDIFY")
    solidify.thickness = 0.14
    solidify.material_offset = 1
    pieces.append(dome)
    pieces.append(add_primitive("cylinder", collection, trim, vertices=24, radius=0.14, depth=0.9, location=(drum_center[0], drum_center[1], dome_base_z + dome_radius + 0.3)))
    annex_size = (9.0, 6.0, 4.0)
    annex_center = (-4.4, 0.2)
    annex = add_primitive("cube", collection, plaster, size=1.0, location=(*annex_center, annex_size[2] / 2 + 0.3))
    annex.scale = annex_size
    pieces.append(annex)
    parapet = add_primitive("cube", collection, concrete, size=1.0, location=(*annex_center, annex_size[2] + 0.42))
    parapet.scale = (annex_size[0] + 0.3, annex_size[1] + 0.3, 0.26)
    pieces.append(parapet)
    pieces.append(add_primitive("cube", collection, stone, size=1.0, location=(*annex_center, 0.2)))
    pieces[-1].scale = (annex_size[0] + 0.3, annex_size[1] + 0.3, 0.8)
    chimney = add_primitive("cube", collection, plaster, size=1.0, location=(annex_center[0] - 2.8, annex_center[1] + 1.5, annex_size[2] + 1.1))
    chimney.scale = (0.7, 0.7, 1.6)
    pieces.append(chimney)
    front_y = annex_center[1] - annex_size[1] / 2
    for window_x in (-7.4, -4.9):
        pieces.append(add_primitive("cube", collection, frames, size=1.0, location=(window_x, front_y - 0.04, 2.6)))
        pieces[-1].scale = (1.15, 0.14, 1.55)
        pieces.append(add_primitive("cube", collection, glass_glow, size=1.0, location=(window_x, front_y - 0.09, 2.6)))
        pieces[-1].scale = (0.95, 0.08, 1.35)
    door_x = -2.0
    pieces.append(add_primitive("cube", collection, frames, size=1.0, location=(door_x, front_y - 0.05, 1.5)))
    pieces[-1].scale = (1.25, 0.14, 2.3)
    door_glass = add_primitive("cube", collection, glass_glow, size=1.0, location=(door_x, front_y - 0.1, 2.35))
    door_glass.scale = (0.8, 0.06, 0.4)
    pieces.append(door_glass)
    for step_index in range(3):
        step = add_primitive("cube", collection, stone, size=1.0, location=(door_x, front_y - 0.5 - step_index * 0.35, 0.35 - step_index * 0.18))
        step.scale = (1.8, 0.5, 0.25)
        pieces.append(step)
    for window_angle in (-60.0, -95.0, -130.0):
        angle = math.radians(window_angle)
        window_location = (drum_center[0] + math.cos(angle) * (drum_radius + 0.02), drum_center[1] + math.sin(angle) * (drum_radius + 0.02), 3.6)
        frame = add_primitive("cube", collection, frames, size=1.0, location=window_location)
        frame.scale = (0.75, 0.16, 1.1)
        frame.rotation_euler = (0.0, 0.0, angle + math.pi / 2)
        glow = add_primitive("cube", collection, glass_glow, size=1.0, location=window_location)
        glow.scale = (0.58, 0.2, 0.92)
        glow.rotation_euler = (0.0, 0.0, angle + math.pi / 2)
        pieces.extend([frame, glow])
    pier = add_primitive("cylinder", collection, trim, vertices=32, radius=0.35, depth=3.0, location=(*drum_center, dome_base_z - 1.2))
    pieces.append(pier)
    tube_length = 4.2
    telescope_elevation = math.radians(52.0)
    tube_direction = Vector((math.sin(slit_direction), -math.cos(slit_direction), 0.0))
    tube_axis = (tube_direction * math.cos(telescope_elevation) + Vector((0.0, 0.0, math.sin(telescope_elevation)))).normalized()
    tube_center = Vector((*drum_center, dome_base_z + 0.5)) + tube_axis * 0.9
    tube = add_primitive("cylinder", collection, telescope_paint, vertices=48, radius=0.42, depth=tube_length, location=tube_center)
    tube.rotation_euler = tube_axis.to_track_quat("Z", "Y").to_euler()
    pieces.append(tube)
    lens_ring = add_primitive("cylinder", collection, trim, vertices=48, radius=0.47, depth=0.25, location=tube_center + tube_axis * (tube_length / 2 - 0.1))
    lens_ring.rotation_euler = tube.rotation_euler
    pieces.append(lens_ring)
    bpy.ops.mesh.primitive_torus_add(major_radius=dome_radius + 0.04, minor_radius=0.09, major_segments=128, minor_segments=12,
                                     location=(*drum_center, dome_base_z + 0.05))
    dome_rail = bpy.context.object
    link_object(dome_rail, collection)
    dome_rail.data.materials.append(trim)
    pieces.append(dome_rail)
    roof_top = annex_size[2] + 0.55
    gutter = add_primitive("cylinder", collection, trim, vertices=16, radius=0.07, depth=annex_size[0], location=(annex_center[0], front_y - 0.2, annex_size[2] + 0.2))
    gutter.rotation_euler = (0.0, math.pi / 2, 0.0)
    pieces.append(gutter)
    downpipe = add_primitive("cylinder", collection, trim, vertices=16, radius=0.055, depth=annex_size[2] + 0.1, location=(annex_center[0] - annex_size[0] / 2 + 0.25, front_y - 0.2, annex_size[2] / 2 + 0.2))
    pieces.append(downpipe)
    mast_location = (annex_center[0] - 2.2, annex_center[1] + 1.2)
    pieces.append(add_primitive("cylinder", collection, trim, vertices=12, radius=0.04, depth=3.4, location=(*mast_location, roof_top + 1.7)))
    for bar_height, bar_length in ((2.6, 1.3), (3.0, 0.9)):
        bar = add_primitive("cylinder", collection, trim, vertices=8, radius=0.018, depth=bar_length, location=(*mast_location, roof_top + bar_height))
        bar.rotation_euler = (0.0, math.pi / 2, 0.4)
        pieces.append(bar)
    dish = add_primitive("sphere", collection, telescope_paint, segments=32, ring_count=16, radius=0.55, location=(annex_center[0] + 2.6, annex_center[1] + 1.4, roof_top + 0.55))
    dish.scale = (1.0, 0.35, 1.0)
    dish.rotation_euler = (0.0, 0.0, 0.5)
    pieces.append(dish)
    rail_side = door_x + 1.05
    for post_index in range(3):
        post_y = front_y - 0.35 - post_index * 0.55
        pieces.append(add_primitive("cylinder", collection, trim, vertices=10, radius=0.025, depth=0.95, location=(rail_side, post_y, 0.85 - post_index * 0.18)))
    handrail = add_primitive("cylinder", collection, trim, vertices=10, radius=0.025, depth=1.25, location=(rail_side, front_y - 0.9, 1.15))
    handrail.rotation_euler = (math.radians(90.0 - 18.0), 0.0, 0.0)
    pieces.append(handrail)
    for window_x in (-7.4, -4.9):
        sill = add_primitive("cube", collection, concrete, size=1.0, location=(window_x, front_y - 0.12, 1.78))
        sill.scale = (1.35, 0.3, 0.09)
        pieces.append(sill)
    for piece in pieces:
        piece.parent = root
        if piece.name == "dome":
            continue
        if tuple(piece.scale) != (1.0, 1.0, 1.0):
            piece.data.transform(Matrix.Diagonal((*piece.scale, 1.0)))
            piece.scale = (1.0, 1.0, 1.0)
        bevel = piece.modifiers.new("worn_edges", "BEVEL")
        bevel.width = 0.03
        bevel.segments = 3
        bevel.limit_method = "ANGLE"
        bevel.harden_normals = False
    interior_light = bpy.data.lights.new("dome_light", "POINT")
    interior_light.energy = 900.0 if STATE["dome_open"] else 0.0
    interior_light.color = (1.0, 0.62, 0.32)
    interior_light.shadow_soft_size = 0.8
    interior_lamp = bpy.data.objects.new("dome_light", interior_light)
    collection.objects.link(interior_lamp)
    interior_lamp.location = (drum_center[0] + 1.2, drum_center[1] + 1.4, dome_base_z + 0.4)
    interior_lamp.parent = root
    door_light = bpy.data.lights.new("door_lamp", "POINT")
    door_light.energy = 60.0 if STATE["window_glow"] > 0 else 0.0
    door_light.color = (1.0, 0.6, 0.3)
    door_light.shadow_soft_size = 0.15
    door_lamp = bpy.data.objects.new("door_lamp", door_light)
    collection.objects.link(door_lamp)
    door_lamp.location = (door_x, front_y - 0.5, 3.15)
    door_lamp.parent = root
    bpy.context.view_layer.update()
    return {
        "root": root,
        "dome_top": root.matrix_world @ Vector((*drum_center, dome_base_z + dome_radius + 0.75)),
        "dome_center": root.matrix_world @ Vector((*drum_center, dome_base_z)),
        "dome_radius": dome_radius,
        "door": root.matrix_world @ Vector((door_x, front_y - 0.6, 0.0)),
        "door_lamp": door_lamp.matrix_world.translation.copy(),
        "telescope_tip": root.matrix_world @ (tube_center + tube_axis * (tube_length / 2)),
    }


def build_torches(collection):
    wood = simple_material("torch_wood", (0.09, 0.06, 0.04), roughness=0.8, pass_index=9)
    iron = simple_material("torch_iron", (0.05, 0.05, 0.05), roughness=0.45, metallic=0.8, pass_index=9)
    flame_strength = 40.0 if STATE["torches"] else 0.0
    flame = simple_material("torch_flame", (0.02, 0.01, 0.0), roughness=1.0, pass_index=10, emission_color=(1.0, 0.45, 0.12), emission_strength=flame_strength)
    lengths = numpy.concatenate([[0.0], numpy.cumsum(numpy.linalg.norm(numpy.diff(PATH_POINTS, axis=0), axis=1))])
    torches = []
    distance_along = 16.0
    side = 1
    while distance_along < lengths[-1] - 6.0:
        index = int(numpy.searchsorted(lengths, distance_along))
        point = PATH_POINTS[index]
        direction = PATH_POINTS[min(index + 1, len(PATH_POINTS) - 1)] - PATH_POINTS[max(index - 1, 0)]
        direction = direction / max(numpy.linalg.norm(direction), 1e-6)
        normal = numpy.array([-direction[1], direction[0]]) * side
        location_xy = point + normal * (PATH_HALF_WIDTH_METERS + 0.7)
        ground = float(terrain_height(location_xy[0], location_xy[1]))
        post = add_primitive("cylinder", collection, wood, vertices=10, radius=0.055, depth=1.5, location=(location_xy[0], location_xy[1], ground + 0.7))
        bowl = add_primitive("cylinder", collection, iron, vertices=12, radius=0.13, depth=0.14, location=(location_xy[0], location_xy[1], ground + 1.5))
        flame_object = add_primitive("ico", collection, flame, subdivisions=2, radius=0.11, location=(location_xy[0], location_xy[1], ground + 1.68))
        flame_object.scale = (1.0, 1.0, 1.9)
        flame_object.visible_shadow = False
        light = bpy.data.lights.new("torch_light", "POINT")
        light.energy = 55.0 if STATE["torches"] else 0.0
        light.color = (1.0, 0.52, 0.2)
        light.shadow_soft_size = 0.12
        lamp = bpy.data.objects.new("torch_light", light)
        collection.objects.link(lamp)
        lamp.location = (location_xy[0], location_xy[1], ground + 1.95)
        torches.append(Vector((location_xy[0], location_xy[1], ground + 1.7)))
        side = -side
        distance_along += TORCH_SPACING_METERS
    log(f"torches: {len(torches)}")
    return torches


def import_asset_collection(name, model_names, parent, pass_index, keep_objects=None):
    collection = make_collection(name, parent)
    layer_collection = find_layer_collection(bpy.context.view_layer.layer_collection, name)
    bpy.context.view_layer.active_layer_collection = layer_collection
    for model_name in model_names:
        gltf_path = next((ASSET_FOLDER / model_name).glob("*.gltf"))
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=str(gltf_path))
        for item in set(bpy.data.objects) - before:
            if item.type != "MESH" or (keep_objects and not any(item.name.startswith(prefix) for prefix in keep_objects)):
                bpy.data.objects.remove(item, do_unlink=True)
                continue
            item.parent = None
            item.location = (0.0, 0.0, 0.0)
            for slot in item.material_slots:
                if slot.material:
                    slot.material.pass_index = pass_index
    layer_collection.exclude = True
    bpy.context.view_layer.active_layer_collection = bpy.context.view_layer.layer_collection
    log(f"assets {name}: {len(collection.objects)} objects")
    return collection


def find_layer_collection(layer_collection, name):
    if layer_collection.name == name:
        return layer_collection
    for child in layer_collection.children:
        found = find_layer_collection(child, name)
        if found:
            return found
    return None


def random_value_node(nodes, data_type, low, high, seed):
    node = nodes.new("FunctionNodeRandomValue")
    node.data_type = data_type
    socket_type = {"FLOAT": "VALUE", "FLOAT_VECTOR": "VECTOR", "INT": "INT"}[data_type]
    minimum = next(socket for socket in node.inputs if socket.name == "Min" and socket.type == socket_type)
    maximum = next(socket for socket in node.inputs if socket.name == "Max" and socket.type == socket_type)
    minimum.default_value, maximum.default_value = low, high
    node.inputs["Seed"].default_value = seed
    output = next(socket for socket in node.outputs if socket.type == socket_type)
    return output


def add_scatter(target, name, collection, attribute, density_per_square_meter, scale_range, seed, sink_meters=0.0):
    group = bpy.data.node_groups.new(name, "GeometryNodeTree")
    group.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    group.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    nodes, links = group.nodes, group.links
    group_input, group_output = nodes.new("NodeGroupInput"), nodes.new("NodeGroupOutput")
    distribute = nodes.new("GeometryNodeDistributePointsOnFaces")
    distribute.distribute_method = "RANDOM"
    distribute.inputs["Seed"].default_value = seed
    named_attribute = nodes.new("GeometryNodeInputNamedAttribute")
    named_attribute.data_type = "FLOAT"
    named_attribute.inputs["Name"].default_value = attribute
    links.new(group_input.outputs[0], distribute.inputs["Mesh"])
    density = nodes.new("ShaderNodeMath")
    density.operation = "MULTIPLY"
    links.new(named_attribute.outputs["Attribute"], density.inputs[0])
    density.inputs[1].default_value = density_per_square_meter
    density_socket = next(socket for socket in distribute.inputs if socket.name == "Density" and socket.enabled)
    links.new(density.outputs[0], density_socket)
    collection_info = nodes.new("GeometryNodeCollectionInfo")
    collection_info.transform_space = "ORIGINAL"
    collection_info.inputs["Collection"].default_value = collection
    collection_info.inputs["Separate Children"].default_value = True
    collection_info.inputs["Reset Children"].default_value = True
    instance = nodes.new("GeometryNodeInstanceOnPoints")
    instance.inputs["Pick Instance"].default_value = True
    links.new(collection_info.outputs[0], instance.inputs["Instance"])
    links.new(random_value_node(nodes, "INT", 0, 9999, seed + 1), instance.inputs["Instance Index"])
    links.new(random_value_node(nodes, "FLOAT_VECTOR", (0.0, 0.0, 0.0), (0.04, 0.04, 2 * math.pi), seed + 2), instance.inputs["Rotation"])
    links.new(random_value_node(nodes, "FLOAT", scale_range[0], scale_range[1], seed + 3), instance.inputs["Scale"])
    if sink_meters:
        set_position = nodes.new("GeometryNodeSetPosition")
        set_position.inputs["Offset"].default_value = (0.0, 0.0, -sink_meters)
        links.new(distribute.outputs["Points"], set_position.inputs["Geometry"])
        links.new(set_position.outputs["Geometry"], instance.inputs["Points"])
    else:
        links.new(distribute.outputs["Points"], instance.inputs["Points"])
    join = nodes.new("GeometryNodeJoinGeometry")
    links.new(group_input.outputs[0], join.inputs[0])
    links.new(instance.outputs["Instances"], join.inputs[0])
    links.new(join.outputs[0], group_output.inputs[0])
    modifier = target.modifiers.new(name, "NODES")
    modifier.node_group = group
    return modifier


def build_vegetation(near, far):
    library = make_collection("asset_library")
    big_firs = import_asset_collection("big_firs", ["fir_tree_01"], library, pass_index=4)
    light_firs = import_asset_collection("light_firs", ["fir_tree_01", "fir_sapling_medium"], library, pass_index=4,
                                         keep_objects=("fir_tree_01_c", "fir_sapling_medium"))
    broadleaf = import_asset_collection("broadleaf", ["island_tree_01", "island_tree_02", "tree_small_02"], library, pass_index=4)
    saplings = import_asset_collection("saplings", ["fir_sapling", "pine_sapling_small", "fir_sapling_medium"], library, pass_index=5)
    grass = import_asset_collection("grass", ["grass_medium_01", "grass_medium_02"], library, pass_index=3)
    flowers = import_asset_collection("flowers", ["dandelion_01", "celandine_01"], library, pass_index=3)
    shrubs = import_asset_collection("shrubs", ["shrub_02", "shrub_03", "shrub_04", "fern_02"], library, pass_index=5)
    rocks = import_asset_collection("rocks", ["boulder_01", "namaqualand_boulder_02", "namaqualand_boulder_03", "namaqualand_boulder_05",
                                              "rock_moss_set_01", "rock_moss_set_02"], library, pass_index=11)
    pebbles = import_asset_collection("pebbles", ["stone_01"], library, pass_index=11)
    deadwood = import_asset_collection("deadwood", ["dead_tree_trunk", "tree_stump_01", "dry_branches_medium_01"], library, pass_index=11)
    add_scatter(near, "near_trees", big_firs, "trees", 1.0 / 60.0, (0.55, 1.2), 7, sink_meters=0.2)
    add_scatter(near, "near_broadleaf", broadleaf, "broadleaf", 1.0 / 45.0, (1.4, 2.6), 41, sink_meters=0.2)
    add_scatter(near, "meadow_trees", broadleaf, "meadow_trees", 1.0 / 900.0, (1.6, 2.8), 43, sink_meters=0.2)
    add_scatter(near, "edge_saplings", saplings, "edge", 0.06, (1.0, 2.2), 47, sink_meters=0.05)
    add_scatter(near, "near_grass", grass, "grass", 30.0, (1.3, 2.7), 13)
    add_scatter(near, "near_flowers", flowers, "flowers", 3.0, (1.6, 2.8), 53)
    add_scatter(near, "near_shrubs", shrubs, "shrubs", 0.09, (0.8, 2.4), 19, sink_meters=0.1)
    add_scatter(near, "edge_shrubs", shrubs, "edge", 0.25, (1.2, 3.2), 59, sink_meters=0.1)
    add_scatter(near, "near_rocks", rocks, "rocks", 0.004, (0.3, 1.1), 23, sink_meters=0.3)
    add_scatter(near, "path_pebbles", pebbles, "pebbles", 0.35, (1.2, 2.6), 61, sink_meters=0.03)
    add_scatter(near, "deadwood", deadwood, "deadwood", 0.006, (0.8, 1.3), 67, sink_meters=0.05)
    add_scatter(far, "far_trees", light_firs, "trees", 1.0 / 170.0, (0.9, 1.6), 31, sink_meters=0.5)


def build_world(state_name):
    if "hdri" in STATE:
        return build_photographed_sky(state_name)
    return build_procedural_sky(state_name)


def build_photographed_sky(state_name):
    """Pure-sky HDRI turned so its sun sits at STATE sun_rotation (degrees from +Y toward +X)"""
    world = bpy.data.worlds.new(state_name)
    bpy.context.scene.world = world
    tree = world.node_tree
    tree.nodes.clear()
    output = tree.nodes.new("ShaderNodeOutputWorld")
    background = tree.nodes.new("ShaderNodeBackground")
    tree.links.new(background.outputs["Background"], output.inputs["Surface"])
    coordinates = tree.nodes.new("ShaderNodeTexCoord")
    mapping = tree.nodes.new("ShaderNodeMapping")
    mapping.vector_type = "POINT"
    tree.links.new(coordinates.outputs["Generated"], mapping.inputs["Vector"])
    sun_texture_u, sun_elevation_degrees = HDRI_SUN[STATE["hdri"]]
    native_angle = math.pi - 2.0 * math.pi * sun_texture_u
    native_azimuth_degrees = math.degrees(math.atan2(math.cos(native_angle), math.sin(native_angle)))
    mapping.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(STATE["sun_rotation"] - native_azimuth_degrees))
    environment = tree.nodes.new("ShaderNodeTexEnvironment")
    environment.image = bpy.data.images.load(str(max(HDRI_FOLDER.glob(STATE["hdri"] + "_*.hdr"), key=lambda path: path.stat().st_size)))
    environment.interpolation = "Cubic"
    tree.links.new(mapping.outputs["Vector"], environment.inputs["Vector"])
    sky_color = environment.outputs["Color"]
    if STATE.get("sky_saturation", 1.0) != 1.0:
        sky_color = hue_saturation(tree, sky_color, saturation=STATE["sky_saturation"])
    if "sky_tint" in STATE:
        sky_color = mix_color(tree, 1.0, sky_color, (*STATE["sky_tint"], 1.0))
        sky_color.node.blend_type = "MULTIPLY"
    tree.links.new(sky_color, background.inputs["Color"])
    background.inputs["Strength"].default_value = STATE["sky_strength"]
    world.cycles.sampling_method = "MANUAL"
    world.cycles.sample_map_resolution = 4096
    world.mist_settings.start = 60.0
    world.mist_settings.depth = 9000.0
    world.mist_settings.falloff = "LINEAR"
    elevation = math.radians(sun_elevation_degrees)
    rotation = math.radians(STATE["sun_rotation"])
    log(f"sky {STATE['hdri']} turned {STATE['sun_rotation'] - native_azimuth_degrees:.1f} degrees")
    return Vector((math.sin(rotation) * math.cos(elevation), math.cos(rotation) * math.cos(elevation), math.sin(elevation)))


def build_procedural_sky(state_name):
    world = bpy.data.worlds.new(state_name)
    bpy.context.scene.world = world
    tree = world.node_tree
    tree.nodes.clear()
    output = tree.nodes.new("ShaderNodeOutputWorld")
    background = tree.nodes.new("ShaderNodeBackground")
    tree.links.new(background.outputs["Background"], output.inputs["Surface"])
    coordinates = tree.nodes.new("ShaderNodeTexCoord")
    direction = tree.nodes.new("ShaderNodeSeparateXYZ")
    tree.links.new(coordinates.outputs["Generated"], direction.inputs["Vector"])
    elevation = math.radians(STATE["sun_elevation"])
    rotation = math.radians(STATE["sun_rotation"])
    sun_direction = Vector((math.sin(rotation) * math.cos(elevation), math.cos(rotation) * math.cos(elevation), math.sin(elevation)))
    up = map_range(tree, direction.outputs["Z"], 0.0, 1.0, 0.0, 1.0, smooth=False)
    if state_name.startswith("night"):
        zenith_blend = math_node(tree, "POWER", up, 0.45)
        sky_color = mix_color(tree, zenith_blend, (0.035, 0.05, 0.12, 1.0), (0.004, 0.007, 0.024, 1.0))
        twilight = math_node(tree, "POWER", math_node(tree, "SUBTRACT", 1.0, up), 14.0)
        horizon_side = map_range(tree, direction.outputs["X"], 0.6, -0.8)
        sky_color = mix_color(tree, math_node(tree, "MULTIPLY", twilight, math_node(tree, "MULTIPLY", horizon_side, 0.6)), sky_color, (0.22, 0.12, 0.2, 1.0))
        star_voronoi = tree.nodes.new("ShaderNodeTexVoronoi")
        star_voronoi.feature = "F1"
        star_voronoi.inputs["Scale"].default_value = 420.0
        tree.links.new(coordinates.outputs["Generated"], star_voronoi.inputs["Vector"])
        star_core = map_range(tree, star_voronoi.outputs["Distance"], 0.09, 0.0)
        star_brightness = math_node(tree, "POWER", map_range(tree, noise_value(tree, coordinates.outputs["Generated"], 300.0, detail=0.0), 0.45, 0.8), 3.0)
        milky_band_coordinate = math_node(tree, "ABSOLUTE", math_node(tree, "ADD", math_node(tree, "MULTIPLY", direction.outputs["X"], 0.75), math_node(tree, "MULTIPLY", direction.outputs["Z"], -0.62)))
        milky_band = math_node(tree, "MULTIPLY", map_range(tree, milky_band_coordinate, 0.32, 0.0), map_range(tree, noise_value(tree, coordinates.outputs["Generated"], 7.0, detail=10.0, roughness=0.62), 0.42, 0.72))
        star_density = math_node(tree, "ADD", 0.35, math_node(tree, "MULTIPLY", milky_band, 1.6))
        stars = math_node(tree, "MULTIPLY", math_node(tree, "MULTIPLY", star_core, star_brightness), math_node(tree, "MULTIPLY", star_density, 14.0))
        sky_color = mix_color(tree, math_node(tree, "MULTIPLY", milky_band, 0.22), sky_color, (0.32, 0.3, 0.42, 1.0))
        stars = math_node(tree, "MULTIPLY", stars, map_range(tree, direction.outputs["Z"], 0.03, 0.2))
        sky_color = mix_color(tree, 1.0, sky_color, stars)
        sky_color.node.blend_type = "ADD"
    else:
        sky = tree.nodes.new("ShaderNodeTexSky")
        sky.sky_type = "MULTIPLE_SCATTERING"
        sky.sun_disc = False
        sky.sun_elevation = elevation
        sky.sun_rotation = rotation
        sky.altitude = 300.0
        sky.air_density = 1.0
        sky.aerosol_density = 2.2 if state_name == "dusk" else 1.0
        sky_color = sky.outputs["Color"]
        sky_color = hue_saturation(tree, sky_color, saturation=1.45 if state_name == "dusk" else 1.35, value=1.0)
    plane_x = math_node(tree, "DIVIDE", direction.outputs["X"], math_node(tree, "MAXIMUM", direction.outputs["Z"], 0.035))
    plane_y = math_node(tree, "DIVIDE", direction.outputs["Y"], math_node(tree, "MAXIMUM", direction.outputs["Z"], 0.035))
    combine = tree.nodes.new("ShaderNodeCombineXYZ")
    tree.links.new(math_node(tree, "DIVIDE", plane_x, STATE["cloud_stretch"]), combine.inputs["X"])
    tree.links.new(plane_y, combine.inputs["Y"])
    cloud_noise = noise_value(tree, combine.outputs["Vector"], 0.9, detail=12.0, roughness=0.58)
    cover = STATE["cloud_cover"]
    cloud_alpha = map_range(tree, cloud_noise, cover, cover + 0.17)
    horizon_fade = map_range(tree, direction.outputs["Z"], 0.0, 0.12)
    cloud_alpha = math_node(tree, "MULTIPLY", cloud_alpha, horizon_fade)
    offset_combine = tree.nodes.new("ShaderNodeCombineXYZ")
    tree.links.new(math_node(tree, "ADD", math_node(tree, "DIVIDE", plane_x, STATE["cloud_stretch"]), -sun_direction.x * 0.05), offset_combine.inputs["X"])
    tree.links.new(math_node(tree, "ADD", plane_y, -sun_direction.y * 0.05), offset_combine.inputs["Y"])
    shading_noise = noise_value(tree, offset_combine.outputs["Vector"], 0.9, detail=12.0, roughness=0.58)
    lit_amount = map_range(tree, math_node(tree, "SUBTRACT", cloud_noise, shading_noise), -0.03, 0.05)
    dot = tree.nodes.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    tree.links.new(coordinates.outputs["Generated"], dot.inputs[0])
    dot.inputs[1].default_value = sun_direction
    sun_glow = math_node(tree, "POWER", math_node(tree, "MAXIMUM", dot.outputs["Value"], 0.0), 6.0)
    cloud_color = mix_color(tree, math_node(tree, "MAXIMUM", lit_amount, math_node(tree, "MULTIPLY", sun_glow, 0.8)), (*STATE["cloud_shadow"], 1.0), (*STATE["cloud_lit"], 1.0))
    if not state_name.startswith("night"):
        cloud_color = mix_color(tree, 0.5, cloud_color, sky_color)
        cloud_color.node.blend_type = "MULTIPLY"
        cloud_color = mix_color(tree, 1.0, cloud_color, cloud_color)
        cloud_color.node.blend_type = "ADD"
    final_sky = mix_color(tree, cloud_alpha, sky_color, cloud_color)
    tree.links.new(final_sky, background.inputs["Color"])
    background.inputs["Strength"].default_value = 1.0
    world.mist_settings.start = 60.0
    world.mist_settings.depth = 9000.0
    world.mist_settings.falloff = "LINEAR"
    return sun_direction


def build_sun(sun_direction):
    if STATE["sun_strength"] <= 0.0:
        return None
    light = bpy.data.lights.new("sun", "SUN")
    light.energy = STATE["sun_strength"]
    light.color = STATE["sun_color"]
    light.angle = math.radians(0.6)
    sun = bpy.data.objects.new("sun", light)
    bpy.context.scene.collection.objects.link(sun)
    sun.rotation_euler = sun_direction.to_track_quat("Z", "Y").to_euler()
    return sun


def build_camera():
    camera_data = bpy.data.cameras.new("camera")
    camera_data.lens = CAMERA_LENS_MILLIMETERS
    camera_data.sensor_width = 36.0
    camera_data.clip_start = 0.1
    camera_data.clip_end = 40000.0
    camera = bpy.data.objects.new("camera", camera_data)
    bpy.context.scene.collection.objects.link(camera)
    camera.location = (0.0, 0.0, CAMERA_HEIGHT_METERS)
    camera.rotation_euler = (math.radians(90.0 + CAMERA_PITCH_DEGREES), 0.0, math.radians(-CAMERA_YAW_DEGREES))
    bpy.context.scene.camera = camera
    return camera


def build_compositor(scene, state_name):
    view_layer = scene.view_layers[0]
    view_layer.use_pass_mist = True
    view_layer.use_pass_environment = True
    scene.render.film_transparent = True
    tree = bpy.data.node_groups.new("grade", "CompositorNodeTree")
    scene.compositing_node_group = tree
    nodes, links = tree.nodes, tree.links
    render_layers = nodes.new("CompositorNodeRLayers")
    environment = next(socket for socket in render_layers.outputs if socket.name in ("Env", "Environment"))
    mist = render_layers.outputs["Mist"]
    haze_factor = nodes.new("ShaderNodeMapRange")
    haze_factor.inputs["From Min"].default_value, haze_factor.inputs["From Max"].default_value = 0.0, 1.0
    haze_factor.inputs["To Min"].default_value, haze_factor.inputs["To Max"].default_value = 0.0, STATE["haze_amount"]
    power = nodes.new("ShaderNodeMath")
    power.operation = "POWER"
    links.new(mist, power.inputs[0])
    power.inputs[1].default_value = 0.6
    links.new(power.outputs[0], haze_factor.inputs["Value"])
    hazed = nodes.new("ShaderNodeMix")
    hazed.data_type = "RGBA"
    links.new(haze_factor.outputs["Result"], hazed.inputs[0])
    links.new(render_layers.outputs["Image"], hazed.inputs[6])
    hazed.inputs[7].default_value = (*STATE["haze_color"], 1.0)
    with_alpha = nodes.new("CompositorNodeSetAlpha")
    links.new(hazed.outputs[2], with_alpha.inputs["Image"])
    links.new(render_layers.outputs["Alpha"], with_alpha.inputs["Alpha"])
    over = nodes.new("CompositorNodeAlphaOver")
    links.new(environment, over.inputs["Background"])
    links.new(with_alpha.outputs["Image"], over.inputs["Foreground"])
    bloom = nodes.new("CompositorNodeGlare")
    bloom.inputs["Type"].default_value = "Bloom"
    bloom.inputs["Quality"].default_value = "High"
    bloom.inputs["Threshold"].default_value = 1.2
    bloom.inputs["Strength"].default_value = 0.35
    bloom.inputs["Size"].default_value = 0.6
    links.new(over.outputs["Image"], bloom.inputs["Image"])
    tree.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    group_output = nodes.new("NodeGroupOutput")
    links.new(bloom.outputs["Image"], group_output.inputs[0])


def configure_render(scene):
    scene.render.engine = "CYCLES"
    preferences = bpy.context.preferences.addons["cycles"].preferences
    preferences.compute_device_type = "METAL"
    preferences.get_devices()
    for device in preferences.devices:
        device.use = True
    scene.cycles.device = "GPU"
    scene.render.resolution_x, scene.render.resolution_y = RENDER_WIDTH_PIXELS, RENDER_HEIGHT_PIXELS
    scene.render.resolution_percentage = ARGUMENTS.percent
    scene.cycles.samples = ARGUMENTS.samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.use_denoising = ARGUMENTS.state != "data"
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.cycles.transparent_max_bounces = 16
    scene.cycles.caustics_reflective = False
    scene.cycles.caustics_refractive = False
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except TypeError:
        pass
    scene.view_settings.exposure = STATE["exposure"]


def write_scene_json(scene, camera, observatory, torches, path_name):
    def project(point):
        coordinates = world_to_camera_view(scene, camera, Vector(point))
        return [round(coordinates.x, 5), round(1.0 - coordinates.y, 5), round(coordinates.z, 2)]

    path_samples = []
    for point in PATH_POINTS[::4]:
        path_samples.append(project((point[0], point[1], float(terrain_height(point[0], point[1])) + 0.1)))
    dome_center = observatory["dome_center"]
    dome_radius = observatory["dome_radius"]
    dome_corners = [project(dome_center + Vector(offset)) for offset in ((-dome_radius, 0, 0), (dome_radius, 0, 0), (0, 0, dome_radius + 1.2), (0, -dome_radius, -1.0))]
    summary = {
        "renderSize": [RENDER_WIDTH_PIXELS, RENDER_HEIGHT_PIXELS],
        "torches": [project(point) for point in torches],
        "doorLamp": project(observatory["door_lamp"]),
        "domeTop": project(observatory["dome_top"]),
        "domeCenter": project(dome_center),
        "domeBox": [min(corner[0] for corner in dome_corners), min(corner[1] for corner in dome_corners), max(corner[0] for corner in dome_corners), max(corner[1] for corner in dome_corners)],
        "telescopeTip": project(observatory["telescope_tip"]),
        "path": path_samples,
        "camera": [round(value, 3) for value in camera.location],
    }
    pathlib.Path(path_name).write_text(json.dumps(summary, indent=1))
    log(f"hill top {float(terrain_height(HILL_CENTER[0], HILL_CENTER[1])):.1f}")
    log(f"camera yaw {CAMERA_YAW_DEGREES:.1f} pitch {CAMERA_PITCH_DEGREES:.1f} height {CAMERA_HEIGHT_METERS:.1f}")
    log(f"scene json: dome top {summary['domeTop']} door {summary['doorLamp']}")


def interpolate(keys, time):
    """Piecewise smooth interpolation through (time, value) keys; values may be numbers or tuples"""
    if time <= keys[0][0]:
        return keys[0][1]
    for (time_a, value_a), (time_b, value_b) in zip(keys, keys[1:]):
        if time <= time_b:
            fraction = float(smoothstep(time_a, time_b, time))
            if isinstance(value_a, tuple):
                return tuple(a + (b - a) * fraction for a, b in zip(value_a, value_b))
            return value_a + (value_b - value_a) * fraction
    return keys[-1][1]


def native_azimuth(hdri_name):
    angle = math.pi - 2.0 * math.pi * HDRI_SUN[hdri_name][0]
    return math.degrees(math.atan2(math.cos(angle), math.sin(angle)))


def direction_from(azimuth_degrees, elevation_degrees):
    azimuth, elevation = math.radians(azimuth_degrees), math.radians(elevation_degrees)
    return Vector((math.sin(azimuth) * math.cos(elevation), math.cos(azimuth) * math.cos(elevation), math.sin(elevation)))


# measured on the 2k files: irradiance and colour of each HDRI sun disc (removed from the sky by clamping, replaced by a lamp)
SUN_DAY_IRRADIANCE, SUN_DAY_COLOR = 4.4, (0.99, 1.0, 0.91)
SUN_LOW_IRRADIANCE, SUN_LOW_COLOR = 3.3, (1.0, 0.42, 0.1)
SKY_CLAMP = 20.0
NIGHT_SKY_LEVEL = 0.035


class TimeLapse:
    """Everything that changes between time 0 (day), 1 (sunset) and 2 (night with the dome open)"""

    def __init__(self, scene):
        self.scene = scene
        world = bpy.data.worlds.new("timelapse")
        scene.world = world
        tree = world.node_tree
        tree.nodes.clear()
        output = tree.nodes.new("ShaderNodeOutputWorld")
        background = tree.nodes.new("ShaderNodeBackground")
        background.inputs["Strength"].default_value = 1.0
        tree.links.new(background.outputs["Background"], output.inputs["Surface"])
        coordinates = tree.nodes.new("ShaderNodeTexCoord").outputs["Generated"]
        self.mappings = {}
        self.weights = {}
        total = None
        for key, hdri_name in (("day", HDRI_STATES["day"]["hdri"]), ("sunset", "qwantani_sunset_puresky"), ("night", HDRI_STATES["night"]["hdri"])):
            mapping = tree.nodes.new("ShaderNodeMapping")
            if key == "sunset":
                # tilts the sunset sky about a horizontal axis so its sun sinks below the horizon with the lamp
                self.sunset_tilt = tree.nodes.new("ShaderNodeVectorRotate")
                self.sunset_tilt.rotation_type = "AXIS_ANGLE"
                tree.links.new(coordinates, self.sunset_tilt.inputs["Vector"])
                tree.links.new(self.sunset_tilt.outputs["Vector"], mapping.inputs["Vector"])
            else:
                tree.links.new(coordinates, mapping.inputs["Vector"])
            environment = tree.nodes.new("ShaderNodeTexEnvironment")
            environment.image = bpy.data.images.load(str(max(HDRI_FOLDER.glob(hdri_name + "_*.hdr"), key=lambda path: path.stat().st_size)))
            environment.interpolation = "Cubic"
            tree.links.new(mapping.outputs["Vector"], environment.inputs["Vector"])
            color = environment.outputs["Color"]
            clamp = tree.nodes.new("ShaderNodeVectorMath")
            clamp.operation = "MINIMUM"
            tree.links.new(color, clamp.inputs[0])
            clamp.inputs[1].default_value = (SKY_CLAMP, SKY_CLAMP, SKY_CLAMP)
            color = clamp.outputs["Vector"]
            if key == "sunset":
                color = hue_saturation(tree, color, saturation=1.3)
            if key == "night":
                color = mix_color(tree, 1.0, color, (*HDRI_STATES["night"].get("sky_tint", (0.32, 0.5, 1.0)), 1.0))
                color.node.blend_type = "MULTIPLY"
            weight = tree.nodes.new("ShaderNodeVectorMath")
            weight.operation = "SCALE"
            tree.links.new(color, weight.inputs[0])
            self.mappings[key] = (mapping, native_azimuth(hdri_name))
            self.weights[key] = weight.inputs["Scale"]
            if total is None:
                total = weight.outputs["Vector"]
            else:
                adder = tree.nodes.new("ShaderNodeVectorMath")
                adder.operation = "ADD"
                tree.links.new(total, adder.inputs[0])
                tree.links.new(weight.outputs["Vector"], adder.inputs[1])
                total = adder.outputs["Vector"]
        tree.links.new(total, background.inputs["Color"])
        world.cycles.sampling_method = "MANUAL"
        world.cycles.sample_map_resolution = 2048
        world.mist_settings.start, world.mist_settings.depth, world.mist_settings.falloff = 60.0, 9000.0, "LINEAR"
        sun_light = bpy.data.lights.new("sun", "SUN")
        sun_light.angle = math.radians(0.6)
        self.sun = bpy.data.objects.new("sun", sun_light)
        scene.collection.objects.link(self.sun)
        moon_light = bpy.data.lights.new("moon", "SUN")
        moon_light.angle = math.radians(1.0)
        moon_light.color = (0.62, 0.72, 1.0)
        self.moon = bpy.data.objects.new("moon", moon_light)
        scene.collection.objects.link(self.moon)
        self.moon.rotation_euler = direction_from(52.0, 34.0).to_track_quat("Z", "Y").to_euler()

    def sun_position(self, time):
        azimuth = -72.0 + 46.0 * min(time, 1.0) + 6.0 * max(time - 1.0, 0.0)
        elevation = 44.0 - 39.0 * min(time, 1.0) - 13.0 * min(max(time - 1.0, 0.0) / 0.6, 1.0)
        return azimuth, elevation

    def apply(self, time):
        azimuth, elevation = self.sun_position(time)
        drift = 8.0 * time
        for key, (mapping, native) in self.mappings.items():
            turn = (azimuth if key != "night" else 30.0 + drift) - native + (drift if key != "night" else 0.0)
            mapping.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(turn))
        tilt_degrees = max(0.0, HDRI_SUN["qwantani_sunset_puresky"][1] - elevation)
        self.sunset_tilt.inputs["Axis"].default_value = (math.cos(math.radians(azimuth)), -math.sin(math.radians(azimuth)), 0.0)
        self.sunset_tilt.inputs["Angle"].default_value = math.radians(tilt_degrees)
        toward_sunset = float(smoothstep(0.3, 1.0, time))
        darkness = float(smoothstep(1.0, 1.75, time))
        sky_level = NIGHT_SKY_LEVEL ** darkness
        night_share = float(smoothstep(1.2, 1.8, time))
        self.weights["day"].default_value = 1.0 - toward_sunset
        self.weights["sunset"].default_value = toward_sunset * (1.0 - night_share) * sky_level
        self.weights["night"].default_value = night_share * sky_level
        low_sun = 1.0 - float(smoothstep(5.0, 35.0, elevation))
        above_horizon = float(smoothstep(-2.5, 1.5, elevation))
        self.sun.data.energy = (SUN_DAY_IRRADIANCE + (SUN_LOW_IRRADIANCE - SUN_DAY_IRRADIANCE) * low_sun) * above_horizon
        self.sun.data.color = tuple(a + (b - a) * low_sun for a, b in zip(SUN_DAY_COLOR, SUN_LOW_COLOR))
        self.sun.rotation_euler = direction_from(azimuth, elevation).to_track_quat("Z", "Y").to_euler()
        self.sun.hide_render = above_horizon <= 0.0
        self.moon.data.energy = 0.08 * float(smoothstep(1.3, 1.8, time))
        self.scene.view_settings.exposure = interpolate([(0.0, 0.0), (1.0, -1.1), (1.35, -0.45), (2.0, 0.3)], time)
        haze_color = interpolate([(0.0, (0.62, 0.72, 0.86)), (1.0, (0.75, 0.55, 0.45)), (2.0, (0.02, 0.03, 0.065))], time)
        haze_amount = interpolate([(0.0, 0.2), (1.0, 0.18), (2.0, 0.35)], time)
        tree = self.scene.compositing_node_group
        haze_factor = next(node for node in tree.nodes if node.bl_idname == "ShaderNodeMapRange")
        haze_factor.inputs["To Max"].default_value = haze_amount
        hazed = next(node for node in tree.nodes if node.bl_idname == "ShaderNodeMix")
        hazed.inputs[7].default_value = (*haze_color, 1.0)
        window_glow = 5.0 * float(smoothstep(0.7, 1.05, time)) + 4.0 * float(smoothstep(1.1, 1.6, time))
        principled_of(bpy.data.materials["window_glow"]).inputs["Emission Strength"].default_value = window_glow
        bpy.data.lights["door_lamp"].energy = 60.0 * float(smoothstep(0.75, 1.05, time))
        opening = float(smoothstep(1.62, 1.9, time))
        shutter = bpy.data.objects["dome_shutter"]
        shutter.rotation_axis_angle[0] = math.radians(-100.0) * opening
        bpy.data.lights["dome_light"].energy = 900.0 * float(smoothstep(1.6, 1.85, time))
        torch_lights = sorted((item for item in bpy.data.objects if item.name.startswith("torch_light")), key=lambda item: item.name)
        lit_torches = 0
        for index, lamp in enumerate(torch_lights):
            lit = time >= 1.12 + 0.045 * index
            lamp.data.energy = 55.0 if lit else 0.0
            lit_torches += lit
        flame_level = 40.0 * float(smoothstep(1.12, 1.45, time))
        principled_of(bpy.data.materials["torch_flame"]).inputs["Emission Strength"].default_value = flame_level
        return f"sun {azimuth:.0f}/{elevation:.1f} weights {self.weights['day'].default_value:.2f} {self.weights['sunset'].default_value:.3f} {self.weights['night'].default_value:.3f} exposure {self.scene.view_settings.exposure:.2f} torches {lit_torches} shutter {opening:.2f}"


def render_timelapse(scene, output_folder):
    timelapse = TimeLapse(scene)
    build_compositor(scene, "timelapse")
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_depth = "16"
    scene.render.image_settings.color_mode = "RGB"
    output_folder = pathlib.Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    frame_numbers = [int(value) for value in ARGUMENTS.only.split(",")] if ARGUMENTS.only else range(ARGUMENTS.frames)
    for frame_number in frame_numbers:
        frame_path = output_folder / f"frame_{frame_number:03d}.png"
        if frame_path.exists() and not ARGUMENTS.only:
            continue
        time = 2.0 * frame_number / (ARGUMENTS.frames - 1)
        summary = timelapse.apply(time)
        scene.render.filepath = str(frame_path)
        started = time_module.time()
        bpy.ops.render.render(write_still=True)
        log(f"frame {frame_number:03d} time {time:.3f} {summary} in {time_module.time() - started:.0f}s")


def main():
    scene = reset_scene()
    configure_render(scene)
    world_collection = make_collection("world")
    near, far = build_terrain(world_collection)
    build_river(world_collection)
    observatory = build_observatory(make_collection("observatory"))
    torches = build_torches(make_collection("torches"))
    if not ARGUMENTS.no_scatter:
        build_vegetation(near, far)
    if ARGUMENTS.state == "timelapse":
        camera = build_camera()
        bpy.context.view_layer.update()
        if ARGUMENTS.border:
            min_x, min_y, max_x, max_y = (float(value) for value in ARGUMENTS.border.split(","))
            scene.render.use_border, scene.render.use_crop_to_border = True, True
            scene.render.border_min_x, scene.render.border_max_x = min_x, max_x
            scene.render.border_min_y, scene.render.border_max_y = 1 - max_y, 1 - min_y
        render_timelapse(scene, ARGUMENTS.output or str(RENDER_FOLDER / "timelapse"))
        return
    sun_direction = build_world(ARGUMENTS.state if ARGUMENTS.state in ("day", "dusk", "night", "night_open") else "day")
    build_sun(sun_direction)
    camera = build_camera()
    bpy.context.view_layer.update()
    RENDER_FOLDER.mkdir(exist_ok=True)
    write_scene_json(scene, camera, observatory, torches, RENDER_FOLDER / "scene.json")
    output_path = ARGUMENTS.output or str(RENDER_FOLDER / f"{ARGUMENTS.state}_{ARGUMENTS.percent}.png")
    if ARGUMENTS.state == "data":
        view_layer = scene.view_layers[0]
        view_layer.use_pass_z = True
        view_layer.use_pass_material_index = True
        view_layer.use_pass_mist = True
        scene.render.film_transparent = True
        scene.render.use_compositing = False
        if hasattr(scene.render.image_settings, "media_type"):
            scene.render.image_settings.media_type = "MULTI_LAYER_IMAGE"
        scene.render.image_settings.file_format = "OPEN_EXR_MULTILAYER"
        scene.render.image_settings.color_depth = "32"
        output_path = output_path.replace(".png", ".exr")
    else:
        build_compositor(scene, ARGUMENTS.state)
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_depth = "16"
        scene.render.image_settings.color_mode = "RGB"
    if ARGUMENTS.state == "clay":
        scene.render.film_transparent = False
    if ARGUMENTS.border:
        min_x, min_y, max_x, max_y = (float(value) for value in ARGUMENTS.border.split(","))
        scene.render.use_border, scene.render.use_crop_to_border = True, True
        scene.render.border_min_x, scene.render.border_max_x = min_x, max_x
        scene.render.border_min_y, scene.render.border_max_y = 1 - max_y, 1 - min_y
    scene.render.filepath = output_path
    log(f"rendering {ARGUMENTS.state} at {ARGUMENTS.percent}% with {ARGUMENTS.samples} samples")
    bpy.ops.render.render(write_still=True)
    log(f"wrote {output_path}")


main()
