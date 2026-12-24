from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


DIRECTORY = Path(__file__).with_name("weights")
YUNET = "face_detection_yunet_2023mar.onnx"
YUNET_EP = "face_detection_yunet_e46.onnx"
EXPRESSIONS = "enet_b0_8_best_afew.onnx"
ADAPTED = "enet_b0_8_ravdess_e48.onnx"
PORTRAIT = "enet_b0_8_portrait_e47.onnx"
VGAF = "enet_b0_8_best_vgaf.onnx"

MODELS = {
    ADAPTED: (None, "efef739d756bff5269fe4b3a802f3c31050a140e1ad232ab193cc353fb390b93"),
    PORTRAIT: (None, "f8dc90a1c02da298fbd15e82c6135b18e8beac7a83130072bd2b5ee128dda216"),
    YUNET_EP: (None, "dfc405020eb4df9b1ab52810aa719e4ac2bfa9396fd520cc17565fd166e1f049"),
    YUNET: (
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/"
        "f12e12798e8314f7c074a6656816c048dcc95b7a/models/face_detection_yunet/" + YUNET,
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    EXPRESSIONS: (
        "https://raw.githubusercontent.com/sb-ai-lab/EmotiEffLib/"
        "af833487321c3efdcb1768a91a6c656a1986fdf6/models/affectnet_emotions/onnx/" + EXPRESSIONS,
        "7aa2ea31c1311f4f8aa9d3fdb085d418dd4e7a48c4b9ed41df8c044f91d0213f",
    ),
    VGAF: (
        "https://raw.githubusercontent.com/sb-ai-lab/EmotiEffLib/"
        "af833487321c3efdcb1768a91a6c656a1986fdf6/models/affectnet_emotions/onnx/" + VGAF,
        "fa07e841fd06c7a67ee651ea4e6e4a3a2bb5695f47b37a7da50492526f59c898",
    ),
}


def matches(path: Path, checksum: str) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest() == checksum


def ensure_weight(name: str) -> Path:
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    url, checksum = MODELS[name]
    path = DIRECTORY / name
    if matches(path, checksum):
        return path
    if url is None:
        raise RuntimeError(f"Файл локального эксперимента {name} отсутствует или не прошёл проверку SHA-256.")

    with NamedTemporaryFile(dir=DIRECTORY, suffix=".download", delete=False) as target:
        temporary = Path(target.name)
    try:
        with urlopen(url, timeout=30) as source, temporary.open("wb") as target:
            copyfileobj(source, target)
        if not matches(temporary, checksum):
            raise RuntimeError(f"Не совпала контрольная сумма SHA-256 файла {name}.")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


if __name__ == "__main__":
    for weight, (url, _) in MODELS.items():
        if url is not None or (DIRECTORY / weight).is_file():
            print(f"Проверен файл {ensure_weight(weight).name}")
