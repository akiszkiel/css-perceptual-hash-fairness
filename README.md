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

### Scope: attacks we do not replicate
We replicate only Jain et al.'s black-box NES attack, not their two white-box attacks (WB-Optim and WB-Sampling), because the paper uses those only as a side check that NES is near-optimal (its Fig. 5) and they apply to DCT-based hashes alone, so they cannot support a comparison across all hashes.

### Still to do from Madden et al. (2024)
Done so far: realistic constraints applied to our attack results (`src/constrained_analysis.py`), image-edit robustness (their Table 3, `src/edit_robustness.py`, including NeuralHash), and NeuralHash added as a sixth hash (false-positive rates, edit robustness, NES attacks at thresholds 5 and 10 on all 750 images, and constrained analysis). NeuralHash attacks were capped at 100 iterations (`--max-iters 100`; 26 of 1,500 failed), a tighter cap than the script's default of 2,000 used for the other hashes, so unconstrained success rates are not strictly like-for-like. Not done, so we do not forget:
1. **JSHA attack** (their Sec. 3.1): a soft-label first step (SimBA, NES or ZOsignSGD) followed by the hard-label HSJA step, with 3,000 + 2,000 queries on 100 images. Our implementation (NES + HSJA, NeuralHash) is written and tuned; the full run is pending (see notes below). SimBA, ZOsignSGD and PDQ are not done.
2. **Targeted attacks** (Tables 1 and 4). They report ASR(0.1) = 0% everywhere, and we have only run untargeted attacks.
3. **Random hash-perturbation defense** (Sec. 3.3, Tables 2 and 7-9): both sides done. Cost to legitimate matching per category (python src/defense_analysis.py, results in results/defense/) and the defense's effect on the NES attack (python src/defense_vs_attacks.py, results in results/defense_vs_attacks/); both our extension, flipping only the queried hash. Remaining gap: its effect on the JSHA attack (would need the flip wired into src/jsha.py).
4. **Gradient-noise argument** (Proposition 1, App. A.1): the measurement of hash variation under noise, per hash and category, is done (see notes below). Not done: their signal-to-noise argument.
5. **Hash-inversion attack and defense** (Sec. 3.2 and 4.3, Tables 10-13, Figs. 5-7): decoder network trained on MNIST, CelebA and STL-10. Not started.
6. **NeuralHash at their p = 0.3 level (29 bits)**: not evaluated for edit robustness or attacks. It is a poor matching threshold (about 73% false positives on the combined database), so it is only meaningful as an evasion criterion.
7. **PhotoDNA**: not available to us (proprietary), so it is out of scope.

## Notes: random hash-perturbation defense (cost side)

Run with `python src/defense_analysis.py`; results in `results/defense/`.

- **What it does:** the defense randomly flips a share q of the hash bits to confuse attackers. We measure how often edited copies then stop matching, and false-positive rates.
- **Assumption (ours, the paper does not say):** only the queried hash is flipped, with new random bits each query. q = 0.1, 0.2, 0.3 are the paper's; 0.01 and 0.05 are ours.
- **Cost:** matching often breaks badly; at q = 0.1, aHash and dHash miss every copy at both thresholds. PDQ at T = 70 changes little up to q = 0.2.
- **Categories:** mostly alike. 23 of 586 tests are significant (Holm), but only 2 also have a gap of at least 5 points (our cutoff): PDQ, T = 30, q = 0.1, resize 0.5 (animals 40%, objects 56%, vehicles 72% missed) and resize 0.75 (19%, 29%, 39%).
- **False positives:** fall to zero by q = 0.2, because nearly all matching stops. Category differences in these rates were not tested.
- **Attack side:** measured separately — see the next section.

## Notes: random hash-perturbation defense (attack side)

Run with `python src/defense_vs_attacks.py`; results in `results/defense_vs_attacks/`. The script reuses `flip()` from `src/defense_analysis.py`, so the attack side and cost side use the *same* defense (only the queried hash flipped, random bits, new each query); the reference/database hash stays clean and success is judged on the clean hash. The attack loop mirrors `src/prototype_nes.py` (plain NES); the only change is that each query hash is flipped before the attacker sees it.

- **Within the realistic 5,000-query budget:** no effect. NES already fails on NeuralHash (T = 10) and PDQ (T = 70) at q = 0, so there is nothing for the defense to suppress (`attacks.csv`).
- **Against the unconstrained attack** (NeuralHash, T = 10, `--max-iters 25`, 24 images, `unconstrained.csv`): success falls 62.5% (q = 0) to 37.5% (q = 0.05) to 33.3% (q = 0.10). Most of the drop is by q = 0.05, with diminishing returns after.
- **Trade-off with the cost side:** at q = 0.05 the defense cuts attack success about 25 points while adding about 12 points to missed edited copies (41% to 53% at T = 10); q = 0.10 barely helps the attack side further but raises missed copies to 81%. q = 0.05 is the knee.
- **Caveats:** small sample (24 images, a trend not a precise rate); the effect shows only against the unconstrained attack, since the query budget alone already defeats NES; differs from the authors' code, which flips both compared hashes and only 1-bits (see below). The defense is a mitigation, not a fix — a third of attacks still succeed at q = 0.10. Its effect on JSHA (the attack that beats NeuralHash within budget) is untested.

## Notes: gradient noise

Run with `python src/gradient_noise.py`; results in `results/gradient_noise/`. Noise is added to the 64x64 grayscale proxy (750 images, 20 samples each). This looks at the premise of their Proposition 1 and does not reproduce their signal-to-noise argument.

- Hashes move more as noise grows. At sigma 0.001 most bit hashes rarely change (phash_cont, being continuous, always does).
- Categories are mostly alike. 3 of 24 tests are significant, all dHash; only sigma 0.1 has a gap worth reporting (vehicles move 11.7% of bits, objects 8.6%).
- NeuralHash sigma 0.007 was tuned on 4 images; on the full set it moves the hash by about 1.3 bits on average, below the 2-bit target.

## Notes: the authors' code (for JSHA)

Read, not run: github.com/neddamj/nnhash, commit 6328285 (untargeted attack). It may not be the exact code behind the paper's tables. Where it differs from the paper:

- Success is SSIM >= 0.8, not L2 < 0.1; the 3,000 + 2,000 query budget is not enforced; images are 100 from Imagenette at 224x224.
- NeuralHash is treated as 128 bits (paper: 96).
- The NES step uses one gradient estimate (50 samples), then only adjusts the step size.
- The defense flips both compared hashes during the attack (our cost analysis flips only the queried one), only ever flips 1-bits, and success is judged on clean hashes.
- Possible bugs: HSJA direction signs are reversed from the standard algorithm; noisy images are not clipped before the 8-bit conversion.

We wrote our own JSHA from the paper's description instead (next section).

## Notes: JSHA (NES + HopSkipJump), NeuralHash

Our implementation of their Sec. 3.1 (`src/jsha.py`), not an exact replication. Status: tuned and confirmed; full run pending.

**Run (full job), then compare with the saved NES results:**
```bash
python src/jsha.py --per-category 100 --workers 4 --thresholds 10 28 --config results/jsha/config_neuralhash.json
python src/jsha.py --summary
```
Results go to `results/jsha/attacks.csv`; re-running resumes.

**Setup:** success = hash distance > T bits and L2 per pixel < 0.1 on the 8-bit image; at most 3,000 (step 1) + 2,000 (step 2) queries. T = 10 matches our NES runs (slightly stricter than their p = 0.1); T = 28 is about p = 0.3. T = 19 (p = 0.2) is skipped to save time.

**Differences from the paper / choices it leaves open:**
- Step 1 optimises a 64x64 colour perturbation, upsampled (our Jain attack uses grayscale).
- Step 2 also samples noise at 64x64, and its probe radius is 0.1 x current distance, not the original HopSkipJump formula.
- The result is the lowest-L2 image above T seen by any counted query.
- Our own images (animals, objects, vehicles), not their ImageNet sample.

**Tuning** (on `data/reference_clean`, not on final-run images; `src/tune_jsha.py`):
- Step 1: 12 settings on 6 images at both T = 10 and T = 28. Chosen by hand among settings that always succeeded at both, lowest L2 at 28: 100 samples, sigma 0.03, eta 0.03. The script's single-target rule at T = 10 picked a setting that succeeded on only 1 of 6 images at T = 28. This rule was written after seeing the tuning results.
- Step 2: 12 settings on 6 images at T = 28 only: delta_frac 0.1, 25 samples, resolution 64. At full resolution step 2 barely lowered L2.
- The best step 1 values sit at the edge of the grid, so better ones may exist.

**Confirmation** (20 other images per target):

| | T = 10 | T = 28 |
|---|---|---|
| Success | 20/20 | 20/20 |
| Median L2, step 1 -> final | 0.042 -> 0.021 | 0.082 -> 0.059 |
| Highest final L2 | 0.031 | 0.087 |
| Most queries used | 2,808 | 4,222 |

**Cautions:** median SSIM at T = 28 is 0.71, so report SSIM with success. If success is near 100% in every category, compare L2, SSIM and queries. These results suggest the low NeuralHash success of the NES attack under 5,000 queries reflects its settings (800 samples per step, not designed for a budget) more than the hash's robustness.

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
NES attack settings for NeuralHash are tuned, not copied from PDQ (`python src/tune_nes.py --stage sigma|grid|confirm`, results in `results/tuning/`): sigma 0.007 (smallest noise that moves the hash by about 2 bits on average, our own target), then eta 0.03 and mu 0.8 from a 6-setting grid. On 4 images at T = 10 both the tuned and the PDQ settings always succeeded, but the tuned ones needed about half the L2 per pixel (0.020 vs 0.046). Tuning and confirmation used the same 4 images, so this is indicative only. The diversity-variant start values (`EPS_START`) are still copied from PDQ.

The ONNX model runs with **one thread per process** by default (`NEURALHASH_THREADS=1`; set it to 0 for ONNX Runtime's own default). Single-threaded it is faster per hash and lets several worker processes run side by side without competing for cores. The thread count can change floating-point rounding and so, rarely, a bit or two of a hash, so keep it fixed when comparing NeuralHash results. (We reran the NeuralHash edit-robustness and false-positive analyses with 1 thread, and every distance and count matched the earlier default-thread run exactly.)
