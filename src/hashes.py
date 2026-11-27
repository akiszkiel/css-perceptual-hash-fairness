"""Perceptual hashes following Jain et al. (USENIX Security '22), Sec. 5.1.

All hash functions take a float image in [0, 1] of shape (H, W) or (H, W, 3)
and return a 1-D array (bits as uint8, or float for pHash continuous).
`distance` gives the matching metric (Hamming for bit hashes, Euclidean for
pHash continuous).

Notes on fidelity to the paper:
- pHash / pHash continuous: grayscale -> box blur -> 32x32 -> 2D DCT -> keep
  rows/cols 1..8 (a=1, b=8, i.e. the DC term is skipped) -> median threshold.
  This differs from imagehash.phash, which keeps the DC term.
- aHash: 8x8 grayscale, bit = pixel > mean.
- dHash: 9x8 grayscale (W=9, H=8), bit = left-to-right difference > 0.
- PDQ: delegated to the `pdqhash` library (256 bits); it needs uint8 RGB, so
  the float image is rounded to uint8 first.
"""

import numpy as np
from PIL import Image
from scipy.fft import dctn
from scipy.ndimage import uniform_filter

HASH_NAMES = ("ahash", "dhash", "phash", "phash_cont", "pdq")

# Thresholds from Table 1 of the paper (first two are the "realistic" ones).
THRESHOLDS = {
    "phash_cont": (0.05, 0.6, 1.1, 1.6),
    "phash": (2, 6, 10, 14),
    "ahash": (1, 3, 5, 7),
    "dhash": (1, 4, 9, 12),
    "pdq": (30, 70, 85, 90),
}


def to_gray(img: np.ndarray) -> np.ndarray:
    """RGB float [0,1] -> grayscale float (ITU-R 601 luma). Gray input passes through."""
    img = np.asarray(img, dtype=np.float32)
    if img.ndim == 2:
        return img
    return img @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


def resize(gray: np.ndarray, width: int, height: int) -> np.ndarray:
    """Area-style (box) resize of a float32 2-D array."""
    pil = Image.fromarray(np.ascontiguousarray(gray, dtype=np.float32), mode="F")
    return np.asarray(pil.resize((width, height), Image.BOX), dtype=np.float32)


def ahash(img: np.ndarray) -> np.ndarray:
    small = resize(to_gray(img), 8, 8)
    return (small > small.mean()).astype(np.uint8).ravel()


def dhash(img: np.ndarray) -> np.ndarray:
    small = resize(to_gray(img), 9, 8)
    return (np.diff(small, axis=1) > 0).astype(np.uint8).ravel()


def _phash_vector(img: np.ndarray) -> np.ndarray:
    gray = to_gray(img)
    gray = uniform_filter(gray, size=3, mode="nearest")  # box blur
    small = resize(gray, 32, 32)
    dct = dctn(small, type=2, norm="ortho")
    return dct[1:9, 1:9].ravel().astype(np.float32)  # a=1, b=8


def phash_cont(img: np.ndarray) -> np.ndarray:
    return _phash_vector(img)


def phash(img: np.ndarray) -> np.ndarray:
    vec = _phash_vector(img)
    return (vec > np.median(vec)).astype(np.uint8)


def pdq(img: np.ndarray) -> np.ndarray:
    import pdqhash

    arr = np.asarray(img, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    u8 = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
    bits, _quality = pdqhash.compute(u8)
    return np.asarray(bits, dtype=np.uint8)


_HASHES = {"ahash": ahash, "dhash": dhash, "phash": phash, "phash_cont": phash_cont, "pdq": pdq}


def get_hash(name: str):
    """Return (hash_fn, distance_fn) for a hash name."""
    if name not in _HASHES:
        raise ValueError(f"Unknown hash '{name}'. Choose from {HASH_NAMES}.")
    if name == "phash_cont":
        return _HASHES[name], lambda a, b: float(np.linalg.norm(a - b))
    return _HASHES[name], lambda a, b: int(np.count_nonzero(a != b))
