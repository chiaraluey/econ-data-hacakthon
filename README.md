# econ-graphs

Micro and macro economics graphs labeled correct or incorrect, with explanations, pixel annotations for every element, and step-by-step fixes for wrong graphs. Built for training a model that checks graphs and drives a whiteboard (highlight, move, fix).

- **Import into a product:** [`export/INTEGRATION.md`](export/INTEGRATION.md). Data is in `export/records.jsonl.gz` (schema `export/schema.json`); images are release assets.
- **Dataset details:** [`dataset/README.md`](dataset/README.md), taxonomy in [`dataset/TAXONOMY.md`](dataset/TAXONOMY.md).
- **Generate synthetic data:** `python3 generate.py --per 40 --out dataset/synthetic --jobs 8`
- **Train the baseline (CPU):** `python3 train/data.py && python3 train/train.py --epochs 15`
- **Whiteboard viewer:** `python3 -m http.server`, then open `/viewer/index.html`
- **Rebuild the export:** `python3 export.py`
