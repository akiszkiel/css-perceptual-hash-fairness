# Evaluating the Robustness of Perceptual Hashing in Client-Side Scanning

A study of how robust perceptual-hashing–based **client-side scanning (CSS)** is against
adversarial image modifications replicating Jain et al. (2022), extending with the realistic
constraints and attacks of Madden et al. (2024), and evaluating a bit-flip defense, with
NeuralHash and a fairness-by-category analysis added by us.

**Team:** Aleksandra Kiszkiel · Lluvia Gomez

## Project Overview

Client-side scanning is a proposed way to detect known illegal images (e.g. CSAM) without breaking end-to-end encryption: instead of scanning in the cloud, the user's device computes a **perceptual hash** of each image and compares it against a database of hashes of known prohibited content *before* the image is encrypted. The whole approach rests on one assumption that visually similar images produce similar hashes.

Adversarial modifications break that assumption: an image can be changed just enough that its hash no longer matches, while it still looks the same to a person letting prohibited content slip through. This project measures how easily that can be done, under both idealized and realistic conditions, across six hashing algorithms.

> **Research question:** How robust is perceptual-hashing–based client-side scanning against adversarial image modifications?

## Approach

```
1. Replicate → Jain et al.'s black-box NES detection-avoidance attack, on 6 hashes
2. Extend → Madden et al.'s realistic limits (query budget, distortion, hash distance)
                + a second, budget-efficient attack (JSHA)
3. Evaluate → a random bit-flip defense, plus fairness across image categories
```

**Hashes tested:** aHash, dHash, pHash, continuous pHash, PDQ, and NeuralHash (the last two are the real-world deployed ones).
**Image categories:** animals, objects, vehicles (250 each, from ImageNet).

## Setup

```bash
pip install -r requirements.txt
```

**NeuralHash** (the optional sixth hash) is not in the repo — build it once on macOS (see **Building NeuralHash** at the end), then add it to any script with `--hashes neuralhash`.

## Data

We use the **ImageNet (ILSVRC 2012) validation set** — not stored in the repo, so each user downloads their own copy. `download_data.py` resizes every image to **256×256** and sorts them into:

| Folder | Images | Used for |
|---|---|---|
| `animals` | 250 | adversarial attacks |
| `vehicles` | 250 | adversarial attacks |
| `objects` | 250 | adversarial attacks |
| `reference_clean` | 2,000 | false-positive queries + threshold tuning |

The three category folders (**750 images, balanced 250 each**) are the attack set, kept separate so results can be compared across content types for the fairness analysis. `reference_clean` is a held-out pool of unrelated images.

**Download**
1. Create a Hugging Face account and accept the terms at <https://huggingface.co/datasets/ILSVRC/imagenet-1k>
2. `hf auth login` (paste a read token)
3. `python3 download_data.py`

## How To Run

All commands run from the repo root; CSVs resume if re-run (existing rows are skipped).

```bash
# 1. Core replication — the NES attack
python src/run_experiment.py --per-category 20 --workers 4          # quick smoke test
python src/run_experiment.py --per-category 250 --workers 4         # full run (5 Jain hashes)
python src/run_experiment.py --hashes neuralhash --per-category 250 --max-iters 100   # + NeuralHash
python src/summarize.py

# 2. Extensions and analyses
python src/constrained_analysis.py                                 # Madden's realistic limits

# JSHA attack — NeuralHash, then PDQ (each with its own tuned config)
python src/jsha.py --per-category 100 --workers 4 --thresholds 10 28 --config results/jsha/config_neuralhash.json
python src/jsha.py --hash pdq --per-category 100 --workers 4 --thresholds 30 70 --config results/jsha/pdq/config_pdq.json --out results/jsha/attacks_pdq.csv
python src/jsha.py --summary

python src/edit_robustness.py                                      # benign-edit robustness
python src/fpr_analysis.py                                         # false-positive rates
python src/run_diversity.py                                        # perturbation diversity
python src/gradient_noise.py                                       # hash variation under noise
python src/gradient_snr.py                                         # SNR of the gradient estimate (reads its output)
python src/defense_analysis.py                                     # defense: cost side
python src/defense_vs_attacks.py                                   # defense vs NES
python src/defense_vs_jsha.py --per-category 15 --q 0 0.05 0.1 --workers 4 --config results/jsha/config_neuralhash.json   # defense vs JSHA

# 3. Figures
python src/make_comparison_figure.py
python src/make_grid_figure.py
python src/plot_fpr.py
```

## Key Results

**1. Without limits, the attacks win** (black-box NES, 9,000 attacks = 750 images × 6 hashes × 2 thresholds):

| Hash | Thresholds | Attack success | Median SSIM |
|---|---|---|---|
| aHash | 1 / 3 | 99.9% / 99.9% | 0.997 / 0.991 |
| dHash | 1 / 4 | 100% / 100% | 0.998 / 0.995 |
| pHash | 2 / 6 | 100% / 100% | 0.991 / 0.975 |
| continuous pHash | 0.05 / 0.6 | 100% / 100% | 0.998 / 0.984 |
| PDQ | 30 / 70 | 100% / 100% | 0.942 / 0.877 |
| NeuralHash | 5 / 10 | 98.3% / 98.3% | 0.968 / 0.933 |

Overall **99.7%** evade; **95.1%** still evade after the image is saved as a real 8-bit file.

**2. Realistic limits mostly stop NES — and it's the query budget, not distortion** (same attacks, re-scored):

| Constraint applied | Attack success |
|---|---|
| None (baseline) | 95.1% |
| Distortion only (L2/pixel < 0.1) | 91.8% |
| Query budget only (≤ 5,000) | 13.4% |
| Both (realistic) | 13.4% |

Per hash under both limits: continuous pHash **48.1%**, dHash 14.4%, aHash 11.8%, pHash 5.9%,
NeuralHash **0.3%**, PDQ **~0%**.

**3. But robustness depends on the attack** — a budget-efficient attack (JSHA) breaks the
deployed hashes anyway, within the *same* 5,000-query budget where NES scored ~0%:

| Hash, threshold | NES | JSHA |
|---|---|---|
| NeuralHash, T = 10 | ~0% | **100%** |
| PDQ, T = 30 | ~0% | **100%** |
| PDQ, T = 70 | ~0% | **84.3%** |

**4. Evasion has a cost** — stricter thresholds force larger, visible changes and more queries:

| Hash | T | Success | Median L2/px | Median SSIM | Median queries |
|---|---|---|---|---|---|
| NeuralHash | 10 | 100% | 0.020 | 0.92 | 2,303 |
| NeuralHash | 28 | 96% | 0.055 | 0.70 | 2,808 |
| PDQ | 30 | 100% | 0.020 | 0.93 | 2,255 |
| PDQ | 70 | 84% | 0.071 | 0.62 | 3,148 |

**5. The defense works, at a price** — flipping a share *q* of hash bits of every queried hash (NeuralHash, T = 10):

| q | JSHA evasion (45 images) | JPEG q70 missed | Resize 0.75 missed |
|---|---|---|---|
| 0 (no defense) | 100% | 0% | 0.3% |
| 0.05 | 0% | 0% | 9% |
| 0.10 | 0% | 27% | 85% |

"Missed" = share of edited copies (all 750 images) that no longer match their original. The JSHA
column assumes an attacker who does not adapt to the defense.

**6. Fairness cuts both ways** — under the realistic limits, evasion success differs significantly
by image category for dHash and aHash (not for the other hashes, and not in the unconstrained runs).
False-positive rates also vary by category at loose thresholds (e.g. 35–43% at NeuralHash T = 29, with
~73% of unrelated images flagged on the combined database), but we did not test those differences.

Edit robustness, perturbation diversity and the category comparison are in `results/edit_robustness/`,
`results/diversity/` and `results/category_comparison/`.

## Scripts

| File | Description |
|---|---|
| `download_data.py` | Fetch the ImageNet sample from Hugging Face and sort into categories |
| `hashes.py` | The six perceptual hashes (five Jain + NeuralHash) |
| `prototype_nes.py` | Single-image prototype of the black-box NES attack |
| `run_experiment.py` | Batch NES attack over the dataset → `results/attacks/` |
| `summarize.py` | Per-hash/threshold summary of attack results |
| `constrained_analysis.py` | Apply Madden's realistic limits to NES results |
| `jsha.py` | JSHA attack (NES soft-label step + HopSkipJump hard-label step) |
| `tune_nes.py`, `tune_jsha.py` | Tune attack settings on held-out images |
| `edit_robustness.py` | Robustness of each hash to benign image edits (Madden Table 3) |
| `fpr_analysis.py`, `plot_fpr.py` | False-positive rates, overall and per category |
| `run_diversity.py`, `analyze_diversity.py` | Perturbation-diversity experiment (Jain Fig. 4) |
| `gradient_noise.py` | Hash variation under small noise (Madden Prop. 1 premise) |
| `gradient_snr.py` | SNR of the gradient estimate from those measurements (Madden App. A.1 formula) |
| `defense_analysis.py` | Random bit-flip defense — cost to legitimate matching |
| `defense_vs_attacks.py` | Defense vs the NES attack |
| `defense_vs_jsha.py` | Defense vs the JSHA attack |
| `compare_categories.py` | Category-level comparison of attack behaviour |
| `make_comparison_figure.py`, `make_grid_figure.py` | Build the qualitative figures |

## Technical Decisions

**Why the black-box (NES) attack?**
It's the realistic threat model: an attacker with the app on their device can send images in and read the resulting hashes, but doesn't have the algorithm's internals. NES estimates the gradient by querying, so it fits that setting and it's the attack Jain's main results rest on.

**Why add NeuralHash and PDQ?**
They're the two perceptual hashes actually *deployed* in the real world (Apple's NeuralHash, Meta's PDQ). The other four are simpler/academic. Testing the deployed ones is what makes therobustness question practically meaningful.

**Why write our own JSHA instead of using the authors' code?**
The available code differs from the paper in ways that affect the result: it judges success by SSIM ≥ 0.8 rather than L2 < 0.1, doesn't enforce the 3,000 + 2,000 query budget, treats NeuralHash as 128 bits (it's 96), and has likely bugs (reversed HopSkipJump signs). We reimplemented JSHA from the paper's description so the budget and success criteria are enforced correctly. (Details in Method Notes below.)

**Why these thresholds?**
Two realistic values per hash a strict and a loose one expressed as a normalized hash distance *p* (the fraction of bits that must differ): about p = 0.1 and p = 0.3, following Madden. This makes thresholds comparable across hashes of different bit-lengths.

**Why a fairness-by-category angle?**
It's our own extension: if robustness or false-positive rates differ by *content type*, the system isn't uniformly reliable a fairness concern a single aggregate number would hide.

**Why reduced scale (750 images)?**
Compute and storage limits. We use a sample per category rather than Jain's full dataset; results are consistent with theirs but should be read as indicative at this scale.

## Scope and Limitations

**Not implemented:** Jain's two white-box attacks; targeted attacks (Madden Tables 1, 4);
hash-inversion (Madden Sec. 3.2); JSHA step-1 variants other than NES (SimBA, ZOsignSGD);
**PhotoDNA** (proprietary — Madden's PhotoDNA numbers are cited for context only).

**Caveats:** reduced scale (above); NES runs were capped at 2,000 iterations (the paper allows 10,000) and NeuralHash at 100, so unconstrained success isn't strictly like-for-like; saving as an 8-bit image costs aHash and dHash the most (success falls from about 100% to 88% and 94% for aHash at T=1 and 3, and to 82% and 90% for dHash at T=1 and 4; other hashes lose 4 points or less); our ONNX NeuralHash can differ from a real device by a few bits; and the defense is a mitigation, not a fix: its effect against an *adaptive* attacker is untested.

## Repository Structure

```
src/                 attack + analysis code (see Scripts above)
results/             output CSVs, summaries and plots per experiment
figures/             qualitative comparison figures for the write-up
docs/                the NeuralHash ONNX conversion patch
download_data.py     fetches + sorts the ImageNet sample
requirements.txt     Python dependencies
notebooks/           single-image walkthrough of the NES attack (01_single_image_replication.ipynb)
data/                images + model files (gitignored — built locally)
```

## Dependencies

Python 3, with packages pinned in `requirements.txt` (NumPy, SciPy, PyTorch + torchvision, scikit-image, LPIPS, pdqhash, onnxruntime, pandas >= 2.2, Hugging Face `datasets` for the download, matplotlib). See `requirements.txt` for versions.

---

# Method Notes

Detailed, per-experiment notes that back up the Key Results our assumptions, tuning choices and how our implementations differ from the source papers.

## Random hash-perturbation defense — cost side

Run with `python src/defense_analysis.py`; results in `results/defense/`.

- **What it does:** the defense randomly flips a share *q* of the hash bits to confuse attackers.
  We measure how often edited copies then stop matching, and false-positive rates.
- **Assumption (ours; the paper does not say):** only the queried hash is flipped, with new random
  bits each query. q = 0.1, 0.2, 0.3 are the paper's; 0.01 and 0.05 are ours.
- **Cost:** matching often breaks badly; at q = 0.1, aHash and dHash miss every copy at both
  thresholds. PDQ at T = 70 changes little up to q = 0.2.
- **Categories:** mostly alike. 23 of 586 tests are significant (Holm), but only 2 also have a gap
  of at least 5 points (our cutoff): PDQ, T = 30, q = 0.1, resize 0.5 (animals 40%, objects 56%,
  vehicles 72% missed) and resize 0.75 (19%, 29%, 39%).
- **False positives:** fall to zero by q = 0.2, because nearly all matching stops. Category
  differences in these rates were not tested.

## Random hash-perturbation defense — attack side

Run with `python src/defense_vs_attacks.py` (vs NES) and `python src/defense_vs_jsha.py` (vs JSHA);
results in `results/defense_vs_attacks/` and `results/defense_vs_jsha/`. The scripts reuse `flip()`
from `src/defense_analysis.py`, so attack and cost sides use the *same* defense (only the queried
hash flipped, random bits, new each query); the reference/database hash stays clean and success is
judged on the clean hash.

- **Against NES, within the 5,000-query budget:** no effect — NES already fails on NeuralHash
  (T = 10) and PDQ (T = 70) at q = 0, so there is nothing for the defense to suppress.
- **Against the unconstrained NES attack** (NeuralHash, T = 10, small sample): success falls from
  ~62% (q = 0) to ~38% (q = 0.05) to ~33% (q = 0.10) — most of the drop by q = 0.05.
- **Against JSHA** (the attack that beats NeuralHash within budget): the defense stops it — success
  falls from 100% (q = 0) to 0% at q = 0.05, for an attacker that does **not** adapt.
- **Trade-off:** at q = 0.05 exact copies and JPEG q70 are still matched and resize 0.75 loses 9%, while JSHA drops to 0%; at q = 0.10 matching breaks for most edits (JPEG q70 27%, resize 0.75 85%) for no further security gain, so q = 0.05 is the knee. We do not quote an average over all 17 edits: it mixes mild edits with 90° rotation and mirroring, which no hash is built to survive.
- **Caveats:** the 0% holds only for an attacker who ignores the defense — an *adaptive* one is
  untested. The NES unconstrained numbers are from a small sample. Our defense differs from the
  authors' code, which flips both compared hashes and only 1-bits.

## Gradient noise

Run with `python src/gradient_noise.py`; results in `results/gradient_noise/`. Noise is added to
the 64×64 grayscale proxy (750 images, 20 samples each). This examines the premise of Madden's
Proposition 1; the SNR section below applies their formula to these measurements.

- Hashes move more as noise grows. At sigma 0.001 most bit hashes rarely change (phash_cont, being
  continuous, always does).
- Categories are mostly alike. 3 of 24 tests are significant, all dHash; only sigma 0.1 has a gap
  worth reporting (vehicles move 11.7% of bits, objects 8.6%).
- NeuralHash sigma 0.007 was tuned on 4 images; on the full set it moves the hash by about 1.3 bits
  on average, below the 2-bit target.

### SNR of the gradient estimate (App. A.1 formula)

Run with `python src/gradient_snr.py` (reads `per_image.csv`, writes `snr.csv`; no new hashing). Their argument: the hash's random variation acts as noise with variance sigma^2, which the 1/beta factor in the gradient estimate amplifies to sigma^2/beta^2, so with unit signal SNR = 20 log10(beta/sigma). Here beta is the noise we add and sigma is the measured spread of the hash distance (fraction of bits). phash_cont is left out (its distance is not a fraction of bits).

- **The paper's number does not hold for our measurements.** They assume sigma about 0.1 and beta about 0.001 (SNR below -40 dB). Our measured sigma at beta = 0.001 is only 0.003 to 0.006, giving -3 to -15 dB (aHash -3, NeuralHash -8, PDQ -10, pHash -13, dHash -15).
- **Direction agrees:** SNR is worst at the smallest beta and rises with it (about +10 to +16 dB at beta = 0.1).
- **Their beta = 0.001 matches only one of our hashes.** In Jain et al. (Sec. 5.2) the NES noise scale is 0.001 only for continuous pHash, which is excluded here; the other hashes use 0.1. So the paper's example does not describe how the attack runs on them.
- **The attacks do not use beta = 0.001.** At the beta each attack uses (0.1 for aHash, dHash, pHash and PDQ; 0.007 for NeuralHash) the formula gives +10 to +16 dB for the first four and +2 dB for NeuralHash, so it does not predict that NES fails.
- **Caveats:** signal power is set to 1 by assumption, as in the paper, and we did not measure the real signal; beta here is per-pixel noise on the 64x64 proxy, and their beta may be defined differently. This checks the formula, not the claim that attacks converge slowly.

## JSHA (NES + HopSkipJump), NeuralHash and PDQ

Our implementation of Madden's Sec. 3.1 (`src/jsha.py`), not an exact replication.

```bash
# NeuralHash
python src/jsha.py --per-category 100 --workers 4 --thresholds 10 28 --config results/jsha/config_neuralhash.json
# PDQ (its own tuned config: 50 NES samples)
python src/jsha.py --hash pdq --per-category 100 --workers 4 --thresholds 30 70 --config results/jsha/pdq/config_pdq.json --out results/jsha/attacks_pdq.csv
python src/jsha.py --summary
```
Results go to `results/jsha/attacks.csv` (NeuralHash) and `results/jsha/attacks_pdq.csv` (PDQ);
re-running resumes.

**Setup:** success = hash distance > T bits **and** L2 per pixel < 0.1 on the 8-bit image; at most
3,000 (step 1) + 2,000 (step 2) queries. T = 10 matches our NES runs (slightly stricter than
Madden's p = 0.1); T = 28 is about p = 0.3.

**Differences from the paper / choices it leaves open:**
- Step 1 optimises a 64×64 colour perturbation, upsampled (our Jain attack uses grayscale).
- Step 2 also samples noise at 64×64, and its probe radius is 0.1 × current distance, not the
  original HopSkipJump formula.
- The result is the lowest-L2 image above T seen by any counted query.
- Our own images (animals, objects, vehicles), not Madden's ImageNet sample.

**Tuning** (on `data/reference_clean`, not on final-run images; `src/tune_jsha.py`): step 1 settings
chosen among those that always succeeded at both T = 10 and T = 28, lowest L2 at 28 (100 samples,
sigma 0.03, eta 0.03); step 2 delta_frac 0.1, 25 samples, resolution 64.

**Confirmation** (20 held-out images per target):

| | T = 10 | T = 28 |
|---|---|---|
| Success | 20/20 | 20/20 |
| Median L2, step 1 → final | 0.042 → 0.021 | 0.082 → 0.059 |
| Most queries used | 2,808 | 4,222 |

**Takeaway:** median SSIM at T = 28 is ~0.70, so always report SSIM alongside success. These results indicate the low NeuralHash success of the NES attack under 5,000 queries reflects its settings (800 samples per step, not designed for a budget) more than the hash's robustness.

## NeuralHash notes

- **Thresholds** (Hamming bits out of 96) are ours, derived from Madden's normalized distances:
  5, 10, 20, 29 (about 0.05, 0.1, 0.2, 0.3). Note T = 29 (p = 0.3) is a poor matching threshold
  (~73% false positives on the combined database), so it is meaningful only as an evasion criterion.
- **NES settings** for NeuralHash are tuned, not copied from PDQ (`src/tune_nes.py`): sigma 0.007,
  eta 0.03, mu 0.8. On 4 images at T = 10 both tuned and PDQ settings always succeeded, but the
  tuned ones needed about half the L2 per pixel (0.020 vs 0.046); indicative only.
- **Threads:** the ONNX model runs one thread per process by default (`NEURALHASH_THREADS=1`; set 0
  for ONNX Runtime's default). Keep it fixed when comparing NeuralHash results, since thread count
  can change floating-point rounding and, rarely, a bit or two of a hash.

---

# Building NeuralHash (macOS, once)

NeuralHash is the optional sixth hash (`--hashes neuralhash`). The model files are Apple's, so they are **not** in the repo (`data/neuralhash/` is gitignored). Each user builds them once from their own Mac.

**1. Copy the model files from your Mac**
```bash
mkdir -p data/neuralhash/raw
cp /System/Library/Frameworks/Vision.framework/Versions/A/Resources/{NeuralHash*,neuralhash_128x96_seed1.dat} data/neuralhash/raw/
```
On macOS 15 these are the `NeuralHashv3b_fp16-current.espresso.*` files. If your macOS differs, locate them with `find /System/Library -iname "*neuralhash*"`.

**2. Install the tools and converter (outside this repo, in its own venv)**
```bash
brew install lzfse
mkdir -p ~/temp-tools && cd ~/temp-tools
git clone https://github.com/AsuharietYgvar/AppleNeuralHash2ONNX.git
git clone https://github.com/AsuharietYgvar/TNN.git
python3 -m venv nh-venv && ./nh-venv/bin/pip install onnx coremltools onnxruntime pillow numpy
```

**3. Decode the structure files (LZFSE) into a working folder**
```bash
mkdir NeuralHash && cd NeuralHash
R=/path/to/this/repo/data/neuralhash/raw
cp $R/neuralhash_128x96_seed1.dat .
dd if=$R/NeuralHashv3b_fp16-current.espresso.net   bs=4 skip=7 | lzfse -decode -o model.espresso.net
dd if=$R/NeuralHashv3b_fp16-current.espresso.shape bs=4 skip=7 | lzfse -decode -o model.espresso.shape
cp $R/NeuralHashv3b_fp16-current.espresso.weights model.espresso.weights
```

**4. Convert to ONNX** (the stock converter fails on the fp16 model, so apply our patch first)
```bash
cd ~/temp-tools/TNN
patch tools/onnx2tnn/onnx-coreml/coreml2onnx.py < /path/to/this/repo/docs/neuralhash/coreml2onnx_fp16.patch
../nh-venv/bin/python tools/onnx2tnn/onnx-coreml/coreml2onnx.py ../NeuralHash
```

**5. Copy the result into the repo and install the runtime**
```bash
cp ~/temp-tools/NeuralHash/model.onnx ~/temp-tools/NeuralHash/neuralhash_128x96_seed1.dat data/neuralhash/
pip install onnxruntime        # already in requirements.txt
```

**Sanity check:** a JPEG-recompressed copy should differ by only a few of the 96 bits, a mirrored copy by about 30+, and an unrelated image by about 45–50. ONNX output can differ from a real iOS device by a few bits (floating point).
