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
- NeuralHash (extension, Madden et al. 2024): Apple's 96-bit neural hash, run
  from an ONNX conversion (see README, "NeuralHash"). Preprocessing follows the
  reference nnhash.py: uint8 RGB -> resize 360x360 -> scale to [-1, 1] -> model
  -> 96x128 seed matrix -> sign. It needs data/neuralhash/{model.onnx,
  neuralhash_128x96_seed1.dat}, which are not in the repo.
"""

import os

import numpy as np
from PIL import Image
from scipy.fft import dctn
from scipy.ndimage import uniform_filter

# The five hashes of Jain et al.; scripts run these by default.
JAIN_HASHES = ("ahash", "dhash", "phash", "phash_cont", "pdq")
# All available hashes. NeuralHash is opt-in (e.g. --hashes neuralhash) because it
# needs the converted model files and is much slower than the others.
HASH_NAMES = JAIN_HASHES + ("neuralhash",)

# Thresholds from Table 1 of the paper (first two are the "realistic" ones).
# NeuralHash (96 bits) has no Jain threshold; ours are Hamming distances taken
# from Madden et al.'s normalized p: 0.05*96~5, 0.1*96~10 (their "similar" level),
# 0.2*96~20, 0.3*96~29 (their untargeted-success level). jsha.py truncates 0.2 and 0.3 to 19 and 28.
THRESHOLDS = {
    "phash_cont": (0.05, 0.6, 1.1, 1.6),
    "phash": (2, 6, 10, 14),
    "ahash": (1, 3, 5, 7),
    "dhash": (1, 4, 9, 12),
    "pdq": (30, 70, 85, 90),
    "neuralhash": (5, 10, 20, 29),
}

NEURALHASH_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "neuralhash")
_NH = {}  # lazily loaded ONNX session and seed matrix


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


def _load_neuralhash():
    if not _NH:
        import onnxruntime

        model = os.path.join(NEURALHASH_DIR, "model.onnx")
        seed = os.path.join(NEURALHASH_DIR, "neuralhash_128x96_seed1.dat")
        if not (os.path.exists(model) and os.path.exists(seed)):
            raise FileNotFoundError(
                f"NeuralHash model files not found in {NEURALHASH_DIR}. See README, section 'NeuralHash'."
            )
        # One thread per session by default: faster for this small network (about 59 vs 38 hashes/s
        # per process here) and lets several worker processes run in parallel without fighting over
        # cores. Override with NEURALHASH_THREADS (0 = ONNX Runtime default). The thread count can
        # change floating-point rounding, so keep it fixed when comparing NeuralHash results.
        opts = onnxruntime.SessionOptions()
        opts.intra_op_num_threads = int(os.environ.get("NEURALHASH_THREADS", "1"))
        _NH["session"] = onnxruntime.InferenceSession(model, sess_options=opts, providers=["CPUExecutionProvider"])
        _NH["input"] = _NH["session"].get_inputs()[0].name
        _NH["seed"] = np.frombuffer(open(seed, "rb").read()[128:], dtype=np.float32).reshape(96, 128)
    return _NH


def neuralhash(img: np.ndarray) -> np.ndarray:
    nh = _load_neuralhash()
    arr = np.asarray(img, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    u8 = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
    # reference nnhash.py: PIL resize (default filter), scale to [-1, 1], NCHW
    small = np.asarray(Image.fromarray(u8).resize((360, 360)), dtype=np.float32) / 255.0 * 2.0 - 1.0
    feat = nh["session"].run(None, {nh["input"]: small.transpose(2, 0, 1)[None]})[0].flatten()
    return (nh["seed"] @ feat >= 0).astype(np.uint8)


_HASHES = {
    "ahash": ahash, "dhash": dhash, "phash": phash, "phash_cont": phash_cont, "pdq": pdq,
    "neuralhash": neuralhash,
}


def get_hash(name: str):
    """Return (hash_fn, distance_fn) for a hash name."""
    if name not in _HASHES:
        raise ValueError(f"Unknown hash '{name}'. Choose from {HASH_NAMES}.")
    if name == "phash_cont":
        return _HASHES[name], lambda a, b: float(np.linalg.norm(a - b))
    return _HASHES[name], lambda a, b: int(np.count_nonzero(a != b))
