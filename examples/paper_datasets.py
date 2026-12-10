"""Load data from the original PaCMAP experiment files."""

import hashlib
import io
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
UPSTREAM_COMMIT = "30d78f8b048bc254193d0a6150051fd38fbe20b1"
BASE_URL = f"https://raw.githubusercontent.com/YingfanWang/PaCMAP/{UPSTREAM_COMMIT}/data"
MAMMOTH_FILE = "mammoth_3d.json"
MAMMOTH_SHA256 = "90791933d127a82a324189dbc914f6c6ddd2eebca6f99d44e5955543f6892edd"

# Each entry describes the feature and label files in the authors' experiment repo.
# The older image arrays were stored with ndarray.dump, which produces a pickle.
_ARRAY_DATASETS = {
    "coil20": (
        (1440, 16384),
        True,
        ("coil_20.npy", "e61e66339d00d4e0f3946454cf0a35a90047f99383c1bf8b62690e94e3a0f2db"),
        (
            "coil_20_labels.npy",
            "a5ef07a0bbcdc56736607ac6a270d3b4b5fd4189fbd5b4f0340b9f603dbea12c",
        ),
    ),
    "mnist": (
        (70000, 784),
        True,
        (
            "mnist_images.npy.zip",
            "74afcc40e14ef4ba441850be6e350128cbfe5c2f2dd337e2952c23d62c8e6957",
        ),
        ("mnist_labels.npy", "a415450f371a89698903f6ea890bbdac93d76a609d886cbcf5d5c6f6f9c7f2f9"),
    ),
    "fashion-mnist": (
        (70000, 784),
        True,
        (
            "fmnist_images.npy.zip",
            "3ac7c5646e94fdffec2293e7470f15e288bfe25f1e2ef91ccc4aa3125655b7d3",
        ),
        ("fmnist_labels.npy", "779d85dee3811273c092a41063e466ce48c10491f6ba98fc6a923922981427a5"),
    ),
    "usps": (
        (9298, 256),
        False,
        ("USPS.npy", "1b12eb948f39d8e4a57431da0cba81589f8b9f025f80ededcc1ff6293384fdc9"),
        ("USPS_labels.npy", "0169d675589d7a55da27c5621ed54ae8a733d6bfb13434a9e957daf4b48e5b69"),
    ),
    "20newsgroups": (
        (18846, 100),
        False,
        ("20NG.npy", "c87e5a1f1e8e7845f6d5626a4024d0d6c51230a626bbc0d7f1b81a9e6ebc93dd"),
        ("20NG_labels.npy", "62e89888071a47dc44e47edc3e1aab17da651b148ed55be2b2eb70e62b81295c"),
    ),
}
DATASETS = ("mammoth", *_ARRAY_DATASETS)


def _check_digest(data, expected, filename):
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected:
        raise ValueError(f"{filename} has SHA-256 {digest}; expected {expected}.")


def _read_verified(filename, expected, data_dir):
    source_path = DATA_DIR / filename
    path = Path(data_dir) / filename
    if source_path.exists():
        path = source_path
    if path.exists():
        data = path.read_bytes()
        _check_digest(data, expected, path)
        return data

    with urlopen(f"{BASE_URL}/{filename}", timeout=60) as response:
        data = response.read()
    _check_digest(data, expected, filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(dir=path.parent, delete=False)
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            temporary.write(data)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return data


def _read_array(info, data_dir, *, legacy_pickle):
    filename, digest = info
    data = _read_verified(filename, digest, data_dir)
    if filename.endswith(".zip"):
        with ZipFile(io.BytesIO(data)) as archive:
            data = archive.read(filename.removesuffix(".zip"))
    # Only allow pickle for exact, checksum-pinned copies of the reviewed upstream files.
    return np.load(io.BytesIO(data), allow_pickle=legacy_pickle)


def load_paper_dataset(name, data_dir=DATA_DIR):
    """Return the original feature rows and labels where included.

    The Mammoth paper experiment used all 10,000 coordinates in row order.
    The example colors those points using their original X coordinates.
    """
    if name == "mammoth":
        data = _read_verified(MAMMOTH_FILE, MAMMOTH_SHA256, data_dir)
        points = np.asarray(json.loads(data), dtype=np.float32)
        if points.shape != (10000, 3):
            raise ValueError(f"Expected 10,000 Mammoth points, got {points.shape}.")
        return points, None

    try:
        shape, legacy_pickle, feature_info, label_info = _ARRAY_DATASETS[name]
    except KeyError:
        raise ValueError(f"Unknown dataset {name!r}. Choose from {', '.join(DATASETS)}.") from None
    features = _read_array(feature_info, data_dir, legacy_pickle=legacy_pickle)
    labels = _read_array(label_info, data_dir, legacy_pickle=legacy_pickle)
    return features.reshape(shape), labels
