"""Baja de Poly Haven (CC0) los modelos y texturas que usa la escena 3D del observatorio, a blender/assets/

Run: python3 fetch_assets.py
"""
import json
import pathlib
import urllib.request

ASSET_FOLDER = pathlib.Path(__file__).resolve().parent / "assets"
BROWSER_HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/605.1.15 (KHTML, like Gecko) Safari/605.1.15"}
MODELS = {
    "pine_tree_01": "1k", "fir_tree_01": "1k", "fir_sapling_medium": "1k",
    "grass_medium_01": "1k", "grass_medium_02": "1k", "shrub_02": "1k",
    "boulder_01": "1k", "namaqualand_boulder_02": "1k", "namaqualand_boulder_05": "1k", "rock_moss_set_01": "1k",
    "island_tree_01": "1k", "island_tree_02": "1k", "tree_small_02": "1k", "pine_sapling_small": "1k", "fir_sapling": "1k",
    "shrub_01": "1k", "shrub_03": "1k", "shrub_04": "1k", "fern_02": "1k", "dandelion_01": "1k", "celandine_01": "1k",
    "grass_bermuda_01": "1k", "dead_tree_trunk": "1k", "tree_stump_01": "1k", "rock_moss_set_02": "1k", "stone_01": "1k",
    "rock_07": "1k", "namaqualand_boulder_03": "1k", "dry_branches_medium_01": "1k",
}
TEXTURES = {
    "sparse_grass": ("Diffuse", "nor_gl", "Rough"),
    "rocky_trail": ("Diffuse", "nor_gl", "Rough"),
    "aerial_grass_rock": ("Diffuse", "nor_gl", "Rough"),
    "plastered_wall_02": ("Diffuse", "nor_gl", "Rough"),
    "forest_ground_04": ("Diffuse", "nor_gl", "Rough"),
    "brown_mud_leaves_01": ("Diffuse", "nor_gl", "Rough"),
    "grass_path_2": ("Diffuse", "nor_gl", "Rough"),
    "rocky_terrain_02": ("Diffuse", "nor_gl", "Rough"),
    "white_plaster_rough_02": ("Diffuse", "nor_gl", "Rough"),
    "rusty_painted_metal": ("Diffuse", "nor_gl", "Rough"),
    "stone_wall_04": ("Diffuse", "nor_gl", "Rough"),
    "roof_slates_02": ("Diffuse", "nor_gl", "Rough"),
    "concrete_moss": ("Diffuse", "nor_gl", "Rough"),
}
# cielos fotografiados (pure sky: sin suelo), uno por estado
HDRIS = {"kloofendal_48d_partly_cloudy_puresky": "16k", "table_mountain_1_puresky": "16k", "qwantani_night_puresky": "16k"}


def fetch_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=BROWSER_HEADERS)) as response:
        return json.load(response)


def download(url, destination):
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(urllib.request.Request(url, headers=BROWSER_HEADERS)) as response:
        destination.write_bytes(response.read())
    print("downloaded", destination.relative_to(ASSET_FOLDER))


def main():
    for hdri_name, resolution in HDRIS.items():
        url = fetch_json(f"https://api.polyhaven.com/files/{hdri_name}")["hdri"][resolution]["hdr"]["url"]
        download(url, ASSET_FOLDER / "hdri" / pathlib.Path(url).name)
    for model_name, resolution in MODELS.items():
        gltf_entry = fetch_json(f"https://api.polyhaven.com/files/{model_name}")["gltf"][resolution]["gltf"]
        model_folder = ASSET_FOLDER / model_name
        download(gltf_entry["url"], model_folder / pathlib.Path(gltf_entry["url"]).name)
        for relative_path, included in gltf_entry.get("include", {}).items():
            download(included["url"], model_folder / relative_path)
    for texture_name, map_names in TEXTURES.items():
        files = fetch_json(f"https://api.polyhaven.com/files/{texture_name}")
        for map_name in map_names:
            entry = files[map_name]["2k"]
            extension = "jpg" if "jpg" in entry else "png"
            url = entry[extension]["url"]
            download(url, ASSET_FOLDER / texture_name / pathlib.Path(url).name)


if __name__ == "__main__":
    main()
