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

## NeuralHash (extension, optional)

Besides the five hashes of Jain et al., `src/hashes.py` can run Apple's NeuralHash
(96 bits), as studied by Madden et al. (2024). It is **opt-in**: scripts use the five
Jain hashes by default, and you add NeuralHash with `--hashes neuralhash`. The model
files are Apple's, so they are **not in the repo** (`data/neuralhash/` is gitignored)
and each teammate builds them once from their own Mac.

### Building the model (macOS, once)

1. Copy the model files from your Mac into `data/neuralhash/raw/`:
   ```bash
   mkdir -p data/neuralhash/raw
   cp /System/Library/Frameworks/Vision.framework/Versions/A/Resources/{NeuralHash*,neuralhash_128x96_seed1.dat} data/neuralhash/raw/
   ```
   On macOS 15 these are the `NeuralHashv3b_fp16-current.espresso.*` files (a half-precision
   model, 3.7 MB of weights). Check with
   `find /System/Library -iname "*neuralhash*"` if your macOS differs.
2. Install the tools and the converter (outside this repo, in its own venv):
   ```bash
   brew install lzfse
   mkdir -p ~/temp-tools && cd ~/temp-tools
   git clone https://github.com/AsuharietYgvar/AppleNeuralHash2ONNX.git
   git clone https://github.com/AsuharietYgvar/TNN.git
   python3 -m venv nh-venv && ./nh-venv/bin/pip install onnx coremltools onnxruntime pillow numpy
   ```
3. Decode the structure files (LZFSE) into a working folder:
   ```bash
   mkdir NeuralHash && cd NeuralHash
   R=/path/to/this/repo/data/neuralhash/raw
   cp $R/neuralhash_128x96_seed1.dat .
   dd if=$R/NeuralHashv3b_fp16-current.espresso.net   bs=4 skip=7 | lzfse -decode -o model.espresso.net
   dd if=$R/NeuralHashv3b_fp16-current.espresso.shape bs=4 skip=7 | lzfse -decode -o model.espresso.shape
   cp $R/NeuralHashv3b_fp16-current.espresso.weights model.espresso.weights
   ```
4. Convert to ONNX. The converter's stock `coreml2onnx.py` fails on the fp16 model
   (`KeyError: 'blob_weights'`), because the weights are named `blob_weights_f16` and stored as
   float16. Apply our patch first, then run it:
   ```bash
   cd ~/temp-tools/TNN
   patch tools/onnx2tnn/onnx-coreml/coreml2onnx.py < /path/to/this/repo/docs/neuralhash/coreml2onnx_fp16.patch
   ../nh-venv/bin/python tools/onnx2tnn/onnx-coreml/coreml2onnx.py ../NeuralHash
   ```
5. Copy the results into the repo and install the runtime:
   ```bash
   cp ~/temp-tools/NeuralHash/model.onnx ~/temp-tools/NeuralHash/neuralhash_128x96_seed1.dat data/neuralhash/
   pip install onnxruntime        # already listed in requirements.txt
   ```

Sanity check: a JPEG-recompressed copy of an image should differ by only a few of the 96
bits, a mirrored copy by about 30+, and an unrelated image by about 45-50. ONNX output can
differ from a real iOS device by a few bits (floating point), per the converter's README.

### Using it
NeuralHash thresholds (Hamming bits out of 96) are ours, derived from Madden et al.'s
normalized distances: 5, 10, 20, 29 (about 0.05, 0.1, 0.2, 0.3). Example:
```bash
python src/edit_robustness.py --hashes neuralhash     # adds NeuralHash to results/edit_robustness/
```
