"""Fetch pinned public experiment inputs locally without extracting any archives."""
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
import shutil

FER = "https://huggingface.co/datasets/clip-benchmark/wds_fer2013/resolve/9399b94167523fe5c40b3a857e24ef931ee4395b/"
OPENCV = "https://raw.githubusercontent.com/opencv/opencv_extra/10e19c33c276d7a5f551120ff3e27e158eb22bea/testdata/cv/tracking/faceocc2/"
INTEL = "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/57978890822836f2b4743852f04f62fc511757e4/"
INPUTS = {
    "faceocc2.webm": (OPENCV+"data/faceocc2.webm", "5ffedeca4fb3acfd65e6f6aa71f016f748628727be1e24914fde2198b42089c5"),
    "gt.txt": (OPENCV+"gt.txt", "7d7b2dc7251e20fbb2fedfc36356ffbc7146ce59f49c21dfe251b8714b87ab88"),
    "pair.mp4": (INTEL+"head-pose-face-detection-female-and-male.mp4", "650166430c4bf9ddc470ac17a86d1fcbd6d76c64e60ed73675fdc6b3e3d3af38"),
    "classnames.txt": (FER+"classnames.txt", "e3a22e6e6e31e2b01b72afdd5e05a7a4ae7fba0a8f7e1a80eea7551dd4c06357"),
    "0.tar": (FER+"test/0.tar", "93ad8bd1ee8d7c931ab1a1372ac56dd5b4ea65dbaac19acd42ef149bfbdccbb8"),
    "1.tar": (FER+"test/1.tar", "f3f57b2079c42d1c94da4688fd8313e150f146f704f73798c1d57880c4fd2006"),
    "2.tar": (FER+"test/2.tar", "17ee8ee8c2721fa95deb24c04045592f76f1d8337e4812ff11301986ab47372c"),
    "3.tar": (FER+"test/3.tar", "3df05541304fbdb05baefcac6782762e95da58dbdefdce328b28ef8ca25ecde7"),
}


def verify(path, expected):
    with path.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected checksum for {path}")


def fetch(root):
    root.mkdir(exist_ok=True)
    for name, (url, expected) in INPUTS.items():
        path = root / name
        if not path.exists():
            with NamedTemporaryFile(dir=root, delete=False) as temp:
                tmp = Path(temp.name)
            try:
                with urlopen(url, timeout=120) as source, tmp.open("wb") as target:
                    shutil.copyfileobj(source, target)
                verify(tmp, expected)
                tmp.rename(path)
            finally:
                tmp.unlink(missing_ok=True)
        verify(path, expected)
        print("Verified", name)


if __name__ == "__main__":
    fetch(Path(".local-data"))
