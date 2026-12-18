"""Mapa de profundidad del plano de atardecer para el parallax del footer

Run: ~/.hermes/cache/scratch/mfluxenv/bin/python make_depth.py
Sale plates/depth.png: blanco = cerca, negro = lejos (cielo), suavizado para que el desplazamiento no rasgue bordes
"""
import pathlib

import cv2
import numpy
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

PLATES_FOLDER = pathlib.Path(__file__).resolve().parent.parent / "plates"
MODEL_NAME = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf"


def estimate_metres(image):
    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
    model = AutoModelForDepthEstimation.from_pretrained(MODEL_NAME).eval()
    with torch.no_grad():
        prediction = model(**processor(images=image, return_tensors="pt")).predicted_depth
    resized = torch.nn.functional.interpolate(prediction[None], size=image.size[::-1], mode="bicubic", align_corners=False)
    return resized[0, 0].numpy()


def main():
    image = Image.open(PLATES_FOLDER / "dusk.png").convert("RGB")
    depth_metres = estimate_metres(image)
    # cercanía en escala inversa: lo lejano (valle, montañas, cielo) se queda casi quieto
    nearness = 1.0 / numpy.maximum(depth_metres, 1.0)
    low, high = numpy.percentile(nearness, [2, 99.5])
    nearness = numpy.clip((nearness - low) / (high - low), 0, 1) ** 0.8
    # el modelo deja el cielo a media distancia: cada columna es cielo hasta el primer borde marcado (cresta, cúpula, pino)
    grey = cv2.GaussianBlur(cv2.cvtColor(numpy.asarray(image), cv2.COLOR_RGB2GRAY).astype(numpy.float32) / 255, (0, 0), 1.5)
    edge_strength = numpy.hypot(cv2.Sobel(grey, cv2.CV_32F, 1, 0), cv2.Sobel(grey, cv2.CV_32F, 0, 1))
    sky_mask = numpy.zeros(grey.shape, numpy.float32)
    for column in range(grey.shape[1]):
        strong_rows = numpy.nonzero(edge_strength[grey.shape[0] // 8:, column] > 0.22)[0]
        sky_bottom = grey.shape[0] // 8 + (strong_rows[0] if len(strong_rows) else grey.shape[0])
        sky_mask[:max(0, sky_bottom - 2), column] = 1
    # cierra rendijas finas (la de la cúpula, huecos entre pinos) para que el parallax no rasgue la silueta
    ground = cv2.morphologyEx((1 - sky_mask).astype(numpy.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    # la cara iluminada de la cúpula casi no tiene borde contra el cielo: su silueta se pone a mano (medida sobre dusk.png)
    cv2.ellipse(ground, (1370, 462), (137, 156), 0, 180, 360, 1, -1)
    cv2.rectangle(ground, (1220, 458), (1522, 600), 1, -1)
    sky_mask = cv2.medianBlur(((1 - ground) * 255).astype(numpy.uint8), 5).astype(numpy.float32) / 255
    cv2.imwrite(str(PLATES_FOLDER / "sky_mask.png"), (sky_mask * 255).astype(numpy.uint8))
    horizon_nearness = numpy.percentile(nearness[sky_mask < 0.5][: nearness.size // 3], 5)
    nearness = numpy.where(sky_mask > 0.5, 0.0, numpy.maximum(nearness, horizon_nearness))
    nearness = cv2.GaussianBlur(nearness.astype(numpy.float32), (0, 0), 3)
    cv2.imwrite(str(PLATES_FOLDER / "depth.png"), (nearness * 255).astype(numpy.uint8))
    print("depth range metres", float(depth_metres.min()), float(depth_metres.max()))


if __name__ == "__main__":
    main()
