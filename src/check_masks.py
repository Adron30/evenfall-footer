"""Vistas de control de las máscaras y de la cúpula abierta (salen en la carpeta scratch del footer)

Run: ~/.hermes/cache/scratch/mfluxenv/bin/python check_masks.py
"""
import json
import pathlib

import cv2
import numpy

WEB_FOLDER = pathlib.Path(__file__).resolve().parent.parent / "web_painted"
CHECK_FOLDER = pathlib.Path.home() / ".hermes/cache/scratch/footer"

scene = json.loads((WEB_FOLDER / "scene.json").read_text())
extension_rows = scene["skyExtensionRows"]
open_plate = cv2.imread(str(WEB_FOLDER / "open.jpg"))
cv2.imwrite(str(CHECK_FOLDER / "open_crop.png"), open_plate[450:1100, 1000:1700])
dusk = cv2.imread(str(WEB_FOLDER / "dusk.jpg"))
masks = cv2.imread(str(WEB_FOLDER / "masks.png"))
details = cv2.imread(str(WEB_FOLDER / "details.png"))
overlay = dusk.copy()
overlay[..., 1] = numpy.maximum(overlay[..., 1], masks[..., 0])
overlay[..., 0] = numpy.maximum(overlay[..., 0], details[..., 0])
for center_x, center_y, half_width in scene["path"]:
    cv2.circle(overlay, (int(center_x), int(center_y)), 3, (0, 0, 255), -1)
    cv2.line(overlay, (int(center_x - half_width), int(center_y)), (int(center_x + half_width), int(center_y)), (0, 255, 255), 1)
cv2.imwrite(str(CHECK_FOLDER / "masks_overlay.jpg"), cv2.resize(overlay[extension_rows:], (1344, 768)))
cv2.imwrite(str(CHECK_FOLDER / "extended_dusk.jpg"), cv2.resize(dusk, (896, int(896 * dusk.shape[0] / dusk.shape[1]))))
print("path points", len(scene["path"]))
