"""Joins a template with its images (base64) and scene.json into a single html that also works opened with a double click

index.html  = Blender time-lapse (render_template.html, web/; the frames stay as files in web/frames/ and load over http)
painted.html = the earlier painted-plate version (template.html, web_painted/)
Run: python3 build.py
"""
import base64
import json
import pathlib

PROJECT_FOLDER = pathlib.Path(__file__).resolve().parent.parent
MIME_TYPES = {".jpg": "image/jpeg", ".png": "image/png"}
PAGES = [
    ("index.html", "render_template.html", "web", {"poster": "poster.jpg", "masks": "masks.png"}),
    ("painted.html", "template.html", "web_painted", {"dusk": "dusk.jpg", "night": "night.jpg", "open": "open.jpg", "masks": "masks.png", "details": "details.png"}),
]


def data_url(path):
    return f"data:{MIME_TYPES[path.suffix]};base64,{base64.b64encode(path.read_bytes()).decode()}"


def main():
    for output_name, template_name, folder_name, asset_files in PAGES:
        folder = PROJECT_FOLDER / folder_name
        if not folder.exists():
            continue
        template = (PROJECT_FOLDER / "src" / template_name).read_text()
        assets = {name: data_url(folder / file_name) for name, file_name in asset_files.items()}
        scene = json.loads((folder / "scene.json").read_text())
        page = template.replace("/*ASSETS*/{}", json.dumps(assets)).replace("/*SCENE*/{}", json.dumps(scene))
        output = PROJECT_FOLDER / output_name
        output.write_text(page)
        print(f"{output} {len(page) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
