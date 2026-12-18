"""Turns the Blender renders into the web assets: the time-lapse frames (WebP, day to night), a poster JPEG, a mask PNG and scene.json

masks.png channels: R nearness from the Z pass (1 near, 0 sky), G sky, B foliage that sways, A river
Run: ~/.hermes/cache/scratch/mfluxenv/bin/python prepare_renders.py
"""
import json
import pathlib

import numpy
import OpenEXR
from PIL import Image, ImageFilter

PROJECT_FOLDER = pathlib.Path(__file__).resolve().parent.parent
RENDER_FOLDER = PROJECT_FOLDER / "blender" / "renders"
WEB_FOLDER = PROJECT_FOLDER / "web"
WEB_WIDTH_PIXELS = 1920
NEAREST_METERS, FARTHEST_METERS = 25.0, 6000.0
GRASS_PASS, TREE_PASS, SHRUB_PASS, RIVER_PASS = 3, 4, 5, 6
TIMELAPSE_FOLDER = RENDER_FOLDER / "timelapse"
FRAME_QUALITY = 80


def to_eight_bit(plate):
    if plate.mode not in ("RGB", "RGBA"):
        plate = Image.fromarray((numpy.asarray(plate).astype(numpy.float32) / 257).astype(numpy.uint8))
    return plate.convert("RGB")


def read_data_pass():
    exr_path = RENDER_FOLDER / "final_data.exr"
    with OpenEXR.File(str(exr_path), separate_channels=True) as exr_file:
        channels = {name: channel for part in exr_file.parts for name, channel in part.channels.items()}
        return (channels["ViewLayer.Depth.Z"].pixels.astype(numpy.float32), channels["ViewLayer.Material Index.X"].pixels.astype(numpy.float32),
                channels["ViewLayer.Combined.A"].pixels.astype(numpy.float32))


def resize_float(values, size, resample=Image.BILINEAR):
    return numpy.asarray(Image.fromarray(values.astype(numpy.float32), mode="F").resize(size, resample))


def main():
    WEB_FOLDER.mkdir(exist_ok=True)
    frame_paths = sorted(TIMELAPSE_FOLDER.glob("frame_*.png"))
    first_plate = Image.open(frame_paths[0])
    web_height_pixels = round(WEB_WIDTH_PIXELS * first_plate.height / first_plate.width)
    web_size = (WEB_WIDTH_PIXELS, web_height_pixels)
    frames_folder = WEB_FOLDER / "frames"
    frames_folder.mkdir(exist_ok=True)
    for old_file in list(frames_folder.glob("*.webp")) + [WEB_FOLDER / name for name in ("day.jpg", "dusk.jpg", "night.jpg")]:
        old_file.unlink(missing_ok=True)
    total_bytes = 0
    for frame_path in frame_paths:
        plate = to_eight_bit(Image.open(frame_path)).resize(web_size, Image.LANCZOS)
        output = frames_folder / (frame_path.stem + ".webp")
        plate.save(output, quality=FRAME_QUALITY, method=6)
        total_bytes += output.stat().st_size
        if frame_path == frame_paths[0]:
            plate.save(WEB_FOLDER / "poster.jpg", quality=80, optimize=True, progressive=True)
    print(f"{len(frame_paths)} frames, {total_bytes / 1e6:.1f} MB")

    depth_meters, material_index, alpha = read_data_pass()
    sky = alpha < 0.5
    depth_meters = numpy.where(sky, FARTHEST_METERS, numpy.clip(depth_meters, NEAREST_METERS, FARTHEST_METERS))
    nearness = 1.0 - numpy.log(depth_meters / NEAREST_METERS) / numpy.log(FARTHEST_METERS / NEAREST_METERS)
    nearness = numpy.where(sky, 0.0, nearness)
    material_index = numpy.round(material_index)
    distance_fade = numpy.clip(1.0 - (depth_meters - 40.0) / 400.0, 0.0, 1.0)
    foliage = (numpy.isin(material_index, [GRASS_PASS, SHRUB_PASS]) * 1.0 + (material_index == TREE_PASS) * 0.35) * distance_fade
    river = (material_index == RIVER_PASS) * 1.0
    channels = []
    for values, blur_radius in ((nearness, 1.5), (sky * 1.0, 1.0), (foliage, 2.0), (river, 1.0)):
        resized = resize_float(values, web_size)
        image = Image.fromarray(numpy.clip(resized * 255, 0, 255).astype(numpy.uint8), mode="L").filter(ImageFilter.GaussianBlur(blur_radius))
        channels.append(image)
    Image.merge("RGBA", channels).save(WEB_FOLDER / "masks.png", optimize=True)

    scene = json.loads((RENDER_FOLDER / "scene.json").read_text())
    nearness_web = numpy.asarray(channels[0]).astype(numpy.float32) / 255

    def to_plate(point):
        x_pixels, y_pixels = point[0] * web_size[0], point[1] * web_size[1]
        sample = nearness_web[int(numpy.clip(y_pixels, 0, web_size[1] - 1)), int(numpy.clip(x_pixels, 0, web_size[0] - 1))]
        return [round(x_pixels, 1), round(y_pixels, 1), round(float(sample), 3)]

    web_scene = {
        "plateWidth": web_size[0],
        "plateHeight": web_size[1],
        "domeTop": to_plate(scene["domeTop"])[:2],
        "torches": [to_plate(point) for point in scene["torches"]],
        "doorLamp": to_plate(scene["doorLamp"]),
        "frameCount": len(frame_paths),
    }
    (WEB_FOLDER / "scene.json").write_text(json.dumps(web_scene, indent=1))
    print(json.dumps(web_scene))
    print("sky fraction", float(sky.mean()), "foliage mean", float(foliage.mean()), "river px", int(river.sum()))


if __name__ == "__main__":
    main()
