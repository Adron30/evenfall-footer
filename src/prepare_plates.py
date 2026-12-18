"""Prepara los planos del footer: alinea noche y cúpula abierta con el atardecer, alarga el cielo hacia arriba
y saca las máscaras que usa el shader (profundidad, cielo, hierba, río, cúpula) y los puntos del camino para las antorchas

Run: ~/.hermes/cache/scratch/mfluxenv/bin/python prepare_plates.py   (después de make_depth.py)
Sale en web_painted/: dusk.jpg, night.jpg, open.jpg, masks.png (R profundidad, G cielo, B hierba), details.png (R río, G cúpula), scene.json
"""
import json
import pathlib

import cv2
import numpy

PROJECT_FOLDER = pathlib.Path(__file__).resolve().parent.parent
PLATES_FOLDER = PROJECT_FOLDER / "plates"
WEB_FOLDER = PROJECT_FOLDER / "web_painted"
SKY_EXTENSION_ROWS = 440          # cielo añadido arriba para poder bajar el observatorio y dejar sitio al texto
CLEAN_SKY_ROWS = 260              # filas de arriba de dusk.png sin cúpula ni nubes
OPEN_DOME_BOX = (1040, 90, 1620, 640)   # x0, y0, x1, y1 en píxeles de dusk.png donde puede cambiar la cúpula abierta


def read_float(name):
    return cv2.imread(str(PLATES_FOLDER / name), cv2.IMREAD_COLOR).astype(numpy.float32) / 255


def gradient_magnitude(image):
    grey = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (0, 0), 2)
    magnitude = numpy.hypot(cv2.Sobel(grey, cv2.CV_32F, 1, 0), cv2.Sobel(grey, cv2.CV_32F, 0, 1))
    return magnitude / (magnitude.max() + 1e-6)


def align_to(reference, moving):
    """Afín por ECC sobre gradientes: la luz cambia entre atardecer y noche, los bordes no"""
    warp = numpy.eye(2, 3, dtype=numpy.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
    _, warp = cv2.findTransformECC(gradient_magnitude(reference), gradient_magnitude(moving), warp, cv2.MOTION_AFFINE, criteria, None, 5)
    aligned = cv2.warpAffine(moving, warp, (reference.shape[1], reference.shape[0]), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)
    return aligned, warp


def masked_blur(image, weight, sigma):
    """Desenfoque que ignora los píxeles con peso 0 (convolución normalizada)"""
    blurred = cv2.GaussianBlur(image * weight[..., None], (0, 0), sigma)
    blurred_weight = cv2.GaussianBlur(weight, (0, 0), sigma)
    return blurred / numpy.maximum(blurred_weight, 1e-4)[..., None]


def composite_open_dome(night, open_dome):
    x0, y0, x1, y1 = OPEN_DOME_BOX
    difference = numpy.abs(cv2.GaussianBlur(open_dome, (0, 0), 3) - cv2.GaussianBlur(night, (0, 0), 3)).max(axis=2)
    changed = (difference > 0.17).astype(numpy.uint8)
    changed[:y0], changed[y1:], changed[:, :x0], changed[:, x1:] = 0, 0, 0, 0
    # solo la mancha conectada a la cúpula (fuera hay cambios sueltos de estrellas y cielo)
    count, labels, statistics, _ = cv2.connectedComponentsWithStats(cv2.dilate(changed, numpy.ones((9, 9), numpy.uint8)))
    largest = 1 + int(numpy.argmax(statistics[1:, cv2.CC_STAT_AREA]))
    changed = (labels == largest).astype(numpy.uint8)
    changed = cv2.morphologyEx(changed, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    changed = cv2.dilate(changed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    # el edit aclara el cielo alrededor: se corrige la baja frecuencia con la del plano de noche fuera de la mancha
    outside = (1 - changed).astype(numpy.float32)
    correction = masked_blur(night - open_dome, outside, 30)
    corrected = numpy.clip(open_dome + correction, 0, 1)
    soft_mask = cv2.GaussianBlur(changed.astype(numpy.float32), (0, 0), 4)
    return night * (1 - soft_mask[..., None]) + corrected * soft_mask[..., None], soft_mask


def extend_sky(image, star_layer=None):
    """Añade cielo arriba: color de la parte alta de cada columna, oscureciéndose hacia el cénit, con el grano/estrellas reflejados"""
    rows = SKY_EXTENSION_ROWS
    top_band = numpy.median(image[:60], axis=0)
    lower_band = numpy.median(image[120:180], axis=0)
    top_band = cv2.GaussianBlur(top_band[None], (0, 0), 40)[0]
    slope_per_row = cv2.GaussianBlur((top_band - cv2.GaussianBlur(lower_band[None], (0, 0), 40)[0])[None], (0, 0), 40)[0] / 120
    distance = numpy.arange(rows, 0, -1, dtype=numpy.float32)[:, None, None]
    # sigue la tendencia del cielo pero cada vez menos, y se apaga hacia un cénit más oscuro
    eased = distance * (1 - numpy.clip(distance / (rows * 2.2), 0, 0.5))
    extension = top_band[None] + slope_per_row[None] * eased
    zenith = top_band.mean(axis=0) * 0.62
    extension = extension + (zenith - extension) * (distance / rows) ** 1.6 * 0.55
    # grano o estrellas: solo de la franja de cielo limpio (por encima de la cúpula), en vaivén hasta cubrir la extensión
    clean_rows = CLEAN_SKY_ROWS
    texture_band = star_layer[:clean_rows] if star_layer is not None else image[:clean_rows] - cv2.GaussianBlur(image[:clean_rows], (0, 0), 6)
    ping_pong = numpy.concatenate([texture_band[::-1], texture_band] * (rows // (2 * clean_rows) + 1), axis=0)
    extension = extension + ping_pong[-rows:]
    return numpy.clip(numpy.concatenate([extension, image], axis=0), 0, 1)


def hue_saturation_value(image):
    hsv = cv2.cvtColor((image * 255).astype(numpy.uint8), cv2.COLOR_BGR2HSV).astype(numpy.float32)
    return hsv[..., 0] * 2, hsv[..., 1] / 255, hsv[..., 2] / 255


def river_mask(dusk, sky_mask):
    hue, saturation, value = hue_saturation_value(dusk)
    pinkish = ((hue > 280) | (hue < 20)) & (value > 0.62) & (saturation > 0.12)
    mask = (pinkish & (sky_mask < 0.5)).astype(numpy.uint8)
    mask[:, 1000:] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, numpy.ones((3, 3), numpy.uint8))
    return cv2.GaussianBlur(mask.astype(numpy.float32), (0, 0), 1.5)


def grass_mask(dusk, sky_mask, depth):
    hue, saturation, value = hue_saturation_value(dusk)
    vegetation = ((hue > 50) & (hue < 170) & (saturation > 0.16)) | ((hue > 250) & (hue < 320) & (saturation > 0.3)) | ((hue > 20) & (hue < 50) & (saturation > 0.3))
    near = numpy.clip((depth - 0.25) / 0.35, 0, 1)
    mask = vegetation.astype(numpy.float32) * near * (sky_mask < 0.5)
    return cv2.GaussianBlur(mask, (0, 0), 2)


def path_points(dusk, sky_mask):
    """Línea central del camino (tierra clara) fila a fila, de la puerta del observatorio hacia abajo"""
    hue, saturation, value = hue_saturation_value(dusk)
    # a la luz del atardecer la tierra del camino sale gris rosada: poco saturada y clara
    earth = (((hue > 280) | (hue < 30)) & (saturation > 0.06) & (saturation < 0.27) & (value > 0.36)).astype(numpy.uint8)
    earth[:, :950] = 0
    earth[:, 1500:] = 0
    earth = cv2.morphologyEx(earth, cv2.MORPH_OPEN, numpy.ones((5, 5), numpy.uint8))
    points = []
    previous_center = None
    for row in range(600, dusk.shape[0], 6):
        columns = numpy.nonzero(earth[row])[0]
        if len(columns) < 4:
            continue
        if previous_center is not None:
            columns = columns[numpy.abs(columns - previous_center) < 60 + (row - 600) * 0.15]
            if len(columns) < 4:
                continue
        left, right = numpy.percentile(columns, [5, 95])
        previous_center = (left + right) / 2
        points.append([float(previous_center), float(row), float((right - left) / 2)])
    return points


def main():
    WEB_FOLDER.mkdir(exist_ok=True)
    dusk = read_float("dusk.png")
    height, width = dusk.shape[:2]
    night_raw = cv2.resize(read_float("night_raw.png"), (width, height), interpolation=cv2.INTER_CUBIC)
    open_raw = cv2.resize(read_float("open_raw.png"), (width, height), interpolation=cv2.INTER_CUBIC)
    night, night_warp = align_to(dusk, night_raw)
    open_aligned = cv2.warpAffine(open_raw, night_warp, (width, height), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)
    open_dome, dome_mask = composite_open_dome(night, open_aligned)
    print("night warp", numpy.round(night_warp, 4).tolist())

    depth = cv2.imread(str(PLATES_FOLDER / "depth.png"), cv2.IMREAD_GRAYSCALE).astype(numpy.float32) / 255
    sky_mask = cv2.imread(str(PLATES_FOLDER / "sky_mask.png"), cv2.IMREAD_GRAYSCALE).astype(numpy.float32) / 255
    river = river_mask(dusk, sky_mask)
    grass = grass_mask(dusk, sky_mask, depth)
    path = path_points(dusk, sky_mask)

    night_stars = night - cv2.GaussianBlur(night, (0, 0), 6)
    extended = {
        "dusk": extend_sky(dusk),
        "night": extend_sky(night, night_stars),
        "open": extend_sky(open_dome, night_stars),
    }
    for name, image in extended.items():
        cv2.imwrite(str(WEB_FOLDER / f"{name}.jpg"), (image * 255).astype(numpy.uint8), [cv2.IMWRITE_JPEG_QUALITY, 86])

    pad = lambda channel, fill: numpy.concatenate([numpy.full((SKY_EXTENSION_ROWS, width), fill, numpy.float32), channel], axis=0)
    # el cielo se suaviza: la máscara sale por columnas y con borde duro dejaba barras verticales en el fundido
    soft_sky = cv2.GaussianBlur(sky_mask, (0, 0), 10)
    masks = numpy.dstack([pad(grass, 0), pad(soft_sky, 1), pad(depth, 0)])          # BGR en disco → RGB = profundidad, cielo, hierba
    details = numpy.dstack([numpy.zeros_like(pad(river, 0)), pad(dome_mask, 0), pad(river, 0)])
    cv2.imwrite(str(WEB_FOLDER / "masks.png"), (masks * 255).astype(numpy.uint8))
    cv2.imwrite(str(WEB_FOLDER / "details.png"), (details * 255).astype(numpy.uint8))

    dome_rows, dome_columns = numpy.nonzero(dome_mask > 0.5)
    scene = {
        "plateWidth": width,
        "plateHeight": height + SKY_EXTENSION_ROWS,
        "skyExtensionRows": SKY_EXTENSION_ROWS,
        "domeTop": [1370, 308 + SKY_EXTENSION_ROWS],
        "slitPivot": [1330, 400 + SKY_EXTENSION_ROWS],
        "openMaskBox": [int(dome_columns.min()), int(dome_rows.min()) + SKY_EXTENSION_ROWS, int(dome_columns.max()), int(dome_rows.max()) + SKY_EXTENSION_ROWS],
        "path": [[x, y + SKY_EXTENSION_ROWS, half_width] for x, y, half_width in path],
    }
    (WEB_FOLDER / "scene.json").write_text(json.dumps(scene, indent=1))
    print("path points", len(path), "open box", scene["openMaskBox"])


if __name__ == "__main__":
    main()
