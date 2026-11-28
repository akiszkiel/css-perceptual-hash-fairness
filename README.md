# css-perceptual-hash-fairness

## Data

We use the **ImageNet (ILSVRC 2012) validation set**, the same source dataset as
Jain et al., accessed via Hugging Face (`ILSVRC/imagenet-1k`). We work at a
reduced scale (a sample per category) rather than the full dataset used in the
paper, due to compute and storage limits.

### Getting the data
The images are **not** stored in this repo. Each
teammate downloads their own copy:

1. Create a Hugging Face account and accept the terms at
   https://huggingface.co/datasets/ILSVRC/imagenet-1k
2. Log in once:  `hf auth login`  (paste a read token)
3. Install the tools:  `pip3 install datasets huggingface_hub Pillow`
4. Run:  `python3 download_data.py`

### What the script produces
Images are resized to 256x256 and sorted into:

| Folder | Count | Contents |
|---|---|---|
| `data/categories/animals/` | 250 | ImageNet classes 0–397 (all animals) |
| `data/categories/vehicles/` | 250 | classes named car, truck, bus, boat, plane, etc. |
| `data/categories/objects/` | 250 | household items (chair, mug, laptop, keyboard, lamp...) |
| `data/reference_clean/` | 2000 | leftover classes, used to calibrate the detection threshold |

The script prints which ImageNet classes landed in each category as a sanity check.

### Not yet included
- **People** category (handled separately, using the face-annotation list) (used for extension..?)
