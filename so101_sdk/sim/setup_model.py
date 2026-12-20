"""Install the pinned follower URDF and its referenced meshes beside the viewer."""

from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree

REV = "141aea7bcac2744d92998e30268c413202a56f96"
ROOT = f"https://raw.githubusercontent.com/TheRobotStudio/SO-ARM100/{REV}"
MODEL = Path(__file__).resolve().parent / "model"


def download(remote: str, local: str) -> Path:
    path = (MODEL / local).resolve()
    if not path.is_relative_to(MODEL):
        raise ValueError(local)
    path.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(f"{ROOT}/{remote}", timeout=45) as response:
        data = response.read()
    if not data or data.startswith(b"version https://git-lfs"):
        raise ValueError(f"Missing asset: {local}")
    path.write_bytes(data)
    return path


if __name__ == "__main__":
    download("LICENSE", "LICENSE")
    urdf = download("Simulation/SO101/so101_new_calib.urdf", "arm.urdf")
    meshes = {item.attrib["filename"] for item in ElementTree.parse(urdf).iter("mesh")}
    for mesh in sorted(meshes):
        download(f"Simulation/SO101/{mesh}", mesh)
    print(f"Installed SO-101 follower with {len(meshes)} meshes at {MODEL}")
