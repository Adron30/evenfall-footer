"""Junta template.html con los planos (base64) y scene.json en un único index.html que funciona abriéndolo con doble clic

Run: python3 build.py
"""
import base64
import json
import pathlib

PROJECT_FOLDER = pathlib.Path(__file__).resolve().parent.parent
WEB_FOLDER = PROJECT_FOLDER / "web"
ASSET_FILES = {"dusk": "dusk.jpg", "night": "night.jpg", "open": "open.jpg", "masks": "masks.png", "details": "details.png"}
MIME_TYPES = {".jpg": "image/jpeg", ".png": "image/png"}


def data_url(path):
    return f"data:{MIME_TYPES[path.suffix]};base64,{base64.b64encode(path.read_bytes()).decode()}"


def main():
    template = (PROJECT_FOLDER / "src" / "template.html").read_text()
    assets = {name: data_url(WEB_FOLDER / file_name) for name, file_name in ASSET_FILES.items()}
    scene = json.loads((WEB_FOLDER / "scene.json").read_text())
    page = template.replace("/*ASSETS*/{}", json.dumps(assets)).replace("/*SCENE*/{}", json.dumps(scene))
    output = PROJECT_FOLDER / "index.html"
    output.write_text(page)
    print(f"{output} {len(page) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
