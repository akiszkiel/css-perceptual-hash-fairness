"""
download_data.py
----------------
Download a small, sorted sample of ImageNet validation images from Hugging Face
and save them into category folders for the perceptual-hashing fairness project.

Categories in THIS script: animals, vehicles, objects, and a 'reference_clean'
pool. The 'people' category is handled in a SEPARATE step later (it needs the
face-annotation list), so it is intentionally left out here.

HOW IT DECIDES THE CATEGORY OF AN IMAGE
- animals : ImageNet class numbers 0-397 (in ImageNet these are all animals).
- vehicles: the class NAME contains a vehicle word (car, truck, bus, boat, ...).
- objects : the class NAME contains a household word (chair, mug, laptop, ...).
- reference_clean: everything left over (used later to set the threshold).

It prints which ImageNet classes landed in 'vehicles' and 'objects' so you can
check they make sense before trusting the data.

Run it from inside the repo folder:   python3 download_data.py
"""

import os
from collections import defaultdict

from datasets import load_dataset

# ---------------- settings you can change ----------------
# Start SMALL to confirm it works. Once the folders look right, raise these to
# the real targets (250 per category, 2000 reference) and run it again.
PER_CATEGORY = 250          # images per category (real target: 250)
REFERENCE_TARGET = 2000    # reference images (real target: 2000)
IMAGE_SIZE = 256           # saved images are IMAGE_SIZE x IMAGE_SIZE
OUT_ROOT = "data"          # top folder (the repo already has data/, gitignored)
# ---------------------------------------------------------

# Whole-word match, so "car" does NOT match "cardigan". We favor precision:
# we only need enough images, not every possible vehicle/object class.
VEHICLE_WORDS = {
    "car", "truck", "bus", "boat", "ship", "airliner", "warplane",
    "convertible", "jeep", "limousine", "minivan", "cab", "racer", "wagon",
    "van", "canoe", "catamaran", "schooner", "minibus", "trolleybus",
    "speedboat", "lifeboat", "fireboat", "gondola",
}
OBJECT_WORDS = {
    "chair", "mug", "cup", "laptop", "notebook", "keyboard",
    "lamp", "lampshade", "desk", "table",
}
ANIMAL_MAX_INDEX = 397     # classes 0..397 are animals in ImageNet

CATEGORIES = ["animals", "vehicles", "objects", "reference_clean"]


def words_of(class_name):
    """Break an ImageNet class name into lowercase words."""
    cleaned = "".join(c.lower() if c.isalpha() else " " for c in class_name)
    return set(cleaned.split())


def category_of(label_index, class_name):
    """Decide which folder an image belongs in."""
    if label_index <= ANIMAL_MAX_INDEX:
        return "animals"
    w = words_of(class_name)
    if w & VEHICLE_WORDS:
        return "vehicles"
    if w & OBJECT_WORDS:
        return "objects"
    return "reference_clean"


def folder_for(category):
    if category == "reference_clean":
        return os.path.join(OUT_ROOT, "reference_clean")
    return os.path.join(OUT_ROOT, "categories", category)


def main():
    print("Connecting to Hugging Face and opening the ImageNet validation set...")
    # streaming=True reads images one at a time instead of downloading all 6 GB
    # up front, so we can stop as soon as the folders are full.
    ds = load_dataset("ILSVRC/imagenet-1k", split="validation", streaming=True)
    class_names = ds.features["label"].names   # 1000 human-readable names

    targets = {c: PER_CATEGORY for c in CATEGORIES}
    targets["reference_clean"] = REFERENCE_TARGET
    for c in CATEGORIES:
        os.makedirs(folder_for(c), exist_ok=True)

    counts = defaultdict(int)
    seen_classes = defaultdict(set)

    for item in ds:
        if all(counts[c] >= targets[c] for c in CATEGORIES):
            break  # every folder is full -> stop
        label = item["label"]
        name = class_names[label]
        c = category_of(label, name)
        if counts[c] >= targets[c]:
            continue  # this folder is already full
        img = item["image"].convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
        img.save(os.path.join(folder_for(c), f"{c}_{counts[c]:04d}.jpg"),
                 "JPEG", quality=95)
        counts[c] += 1
        seen_classes[c].add(name)
        total = sum(counts.values())
        if total % 20 == 0:
            print(f"  saved {total} images so far...", flush=True)

    print("\nDone. Images saved per folder:")
    for c in CATEGORIES:
        print(f"  {c:16s}: {counts[c]}")

    print("\nWhich ImageNet classes landed in vehicles / objects (sanity check):")
    for c in ("vehicles", "objects"):
        names = sorted(seen_classes[c])
        print(f"\n  {c} ({len(names)} classes):")
        for n in names:
            print(f"    - {n}")


if __name__ == "__main__":
    main()
