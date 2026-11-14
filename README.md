# econ-graphs

Micro and macro economics graphs labeled correct or incorrect, with explanations, pixel annotations for every element, and step-by-step fixes for wrong graphs. Built for training a model that checks graphs and drives a whiteboard (highlight, move, fix).

- **Import into a product:** [`export/INTEGRATION.md`](export/INTEGRATION.md). Data is in `export/records.jsonl.gz` (schema `export/schema.json`); images are release assets.
- **Dataset details:** [`dataset/README.md`](dataset/README.md), taxonomy in [`dataset/TAXONOMY.md`](dataset/TAXONOMY.md).
- **Generate synthetic data:** `python3 generate.py --per 40 --out dataset/synthetic --jobs 8`
- **Train the baseline (CPU):** `python3 train/data.py && python3 train/train.py --epochs 15`
- **Whiteboard viewer:** `python3 -m http.server`, then open `/viewer/index.html`
- **Rebuild the export:** `python3 export.py`

## Check drawings offline (Mac/Linux, no internet)

One-time setup (needs internet once):
```bash
python3 -m venv .venv && .venv/bin/pip install torch torchvision pillow numpy
# download model.pt from the data-v1 release into train/
```
Then, fully offline:
```bash
.venv/bin/python check.py drawing.png            # or a folder
```
It prints graph type, correct/wrong, the mistake, why, and how to fix it, and saves `<name>.checked.png` with the suspected error boxed. Verified on macOS (Apple Silicon) with outbound network blocked by `sandbox-exec`; results matched the training machine exactly.

**Optional: plain-English tutor text from Bonsai 4B in LM Studio** (also offline, talks only to localhost):
```bash
lms get https://huggingface.co/prism-ml/Ternary-Bonsai-2-4B-gguf   # Q2_0 + mmproj-Q8_0 (vision), ~1.6 GB
lms server start && lms load ternary-bonsai-2-4b --identifier bonsai-4b -y
.venv/bin/python check.py --explain drawing.png
```
The vision model above decides right/wrong; Bonsai only rewrites the result as tutor text (about 1-2 s per graph with `BONSAI_REASONING=none`, the default). In testing, Bonsai 4B was **not** reliable as a grader or explainer:
- Asked to grade on its own, it called all 3 test drawings wrong, including the 2 correct ones, with made-up reasons.
- Told the checker's answer, it just agreed, including on a deliberately wrong mirrored drawing.
- In 4 of 5 explanations of wrong graphs it added economics errors, for example "MR must be parallel to demand".

Treat the checker's own `why`/`fix` lines as authoritative and Bonsai's text as a draft. `LMSTUDIO_MODEL` selects a larger local model.

## How accurate is it?

Baseline model: `train/model.pt` (ResNet-18, CPU-trained, about 46 MB, in the `data-v1` release). It was trained for 5 epochs on synthetic graphs, then fine-tuned for 4 epochs with 1,012 hand-reviewed real diagrams added. All numbers below are on held-out data the model never trained on.

**Synthetic held-out set** (873 graphs: 206 correct, 667 wrong)

| Task | Accuracy |
|---|---|
| Graph type (41 types) | 99.0% |
| Right vs wrong | 88.2% (correct graphs passed: 90.8%, wrong graphs caught: 87.4%) |
| Which mistake it is (on wrong graphs) | 94.5% |
| Points at the wrong part of the graph (heatmap peak on the faulty element) | 89.4% |

**By drawing style** (same held-out set)

| Style | n | Graph type | Right vs wrong | Which mistake |
|---|---|---|---|---|
| Clean / textbook | 196 | 100% | 90.8% | 98.7% |
| Hand-drawn (marker, pencil, handwriting) | 342 | 98.5% | 88.6% | 96.2% |
| Photo of a hand-drawn graph (tilt, glare, blur) | 335 | 98.8% | 86.3% | 90.2% |

**Real diagrams from Wikimedia Commons** (222 held out, hand-reviewed)

- Right vs wrong: 99.1%. Correct diagrams passed: 99.5%. Wrong diagrams caught: 1 of 2.
- Caution: 220 of these 222 are correct, so a model that always answers "correct" would also score 99.1%. This mainly shows the model no longer rejects real correct diagrams. It says almost nothing about catching real mistakes.
- Before real images were added, the synthetic-only model flagged about 90% of correct real diagrams as wrong. Fine-tuning fixed that.

**Limits, read before relying on it**

- The synthetic test graphs come from the same generator as the training graphs: same mistake types, same drawing styles. High synthetic scores mean the model is good at the generator's mistakes, not at every mistake a person can make.

- Genuinely wrong diagrams are rare online: only 18 among the 1,862 reviewed. So wrong-graph detection on real diagrams is essentially unmeasured. The 87–91% "caught" rates come from synthetic mistakes.
- Mistake type, location, and fix steps are scored only on synthetic graphs. Real diagrams have a right/wrong label but no per-element annotations.
- Hand-drawn results come from synthetic hand-drawn renders, not real photos of people's drawings. Test it on your own photos with `python3 train/predict.py photo.jpg`.
- Metrics files: `train/metrics_synth_only.json`, `train/metrics_finetune.json`, `train/metrics_by_style.json`, and `train/metrics_real.json`. The last one covers all reviewed real images, including training ones, so it overstates accuracy.

