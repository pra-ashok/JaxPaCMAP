"""Keep the paper's original Mammoth input reproducible in source releases."""

import hashlib

import numpy as np

from examples.paper_datasets import DATA_DIR, MAMMOTH_SHA256, load_paper_dataset


def test_bundled_original_mammoth_is_complete_and_checksum_verified():
    raw = (DATA_DIR / "mammoth_3d.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == MAMMOTH_SHA256
    points, labels = load_paper_dataset("mammoth")
    assert points.shape == (10000, 3)
    assert points.dtype == np.float32
    assert np.isfinite(points).all()
    assert labels is None
