# Sea Slug or Impostor? 🐌🪱

A computer-vision model that tells **nudibranchs** (sea slugs) apart from
**polyclad flatworms**, the colourful marine worms that copy them.

Why this pair:

- **Both are extremely colourful.** Nudibranchs are some of the brightest
  animals in the ocean, and many polyclad flatworms have evolved the same
  warning colours (Batesian/Müllerian mimicry). Divers confuse them all the
  time.
- **Colour doesn't settle it, so the model has to learn anatomy.** A nudibranch
  has *rhinophores* (two horn-like sensors) and usually a *gill plume* on its
  back. A flatworm is paper-thin, glides on a ruffled edge, and has
  *pseudotentacles*, which are folds at the front edge rather than true horns.
- **I couldn't find a published classifier for it.** Most "animal A vs B"
  projects are cats vs dogs or one species vs another. This one is a real
  mimicry problem across two phyla (Mollusca vs Platyhelminthes).

## Data

The images come from **iNaturalist's open data** on AWS S3
(`s3://inaturalist-open-data`). That's the full public research database:
hundreds of millions of observations, with the photos licensed under Creative
Commons.

`fetch_data.py` works through the data in five steps:

1. It downloads the taxonomy and collects every species under *Nudibranchia*
   (~4,000 taxa) and *Polycladida* (~600 taxa).
2. It streams the 14 GB observations table and keeps only **research-grade**
   sightings, meaning at least two people agreed on the identification.
3. It streams the 21 GB photos table and keeps the first photo of each sighting.
4. It samples up to 2,500 photos per class, with no single photographer
   allowed more than 2% of a class.
5. It **splits by photographer** (70% train, 15% val, 15% test). Nobody in the
   test set appears in training, so the model can't score well just by
   recognising someone's camera, strobe or dive site.

Credit for every image (photo id, license, link) is written to
`data/manifest.csv`. The images themselves are not committed.

To build a dataset for any other pair of iNaturalist groups, change `--classes`:

```bash
python fetch_data.py --classes "tardigrade=Tardigrada,rotifer=Rotifera"
python fetch_data.py --classes "orchid_mantis=Hymenopus,orchid=Orchidaceae" --per-class 1500
```

## Model

Training uses transfer learning in TensorFlow/Keras:

- **Backbone:** EfficientNetV2-B0, pretrained on ImageNet.
- **Stage 1:** the backbone stays frozen and only a new softmax head is trained.
- **Stage 2:** the top 150 backbone layers are unfrozen and fine-tuned at a
  learning rate of 1e-4, with early stopping.
- **Augmentation:** flips in both directions (underwater photos have no fixed
  "up"), rotation, zoom, contrast and brightness.
- **Imbalance:** class-weighted loss.

It trains on a CPU. No GPU is needed.

## Results

Trained on 3,402 photos. Evaluated on **771 photos from 15% of photographers,
who were completely held out from training.**

| | precision | recall | F1 | photos |
|---|---|---|---|---|
| flatworm | 0.920 | 0.904 | 0.912 | 332 |
| nudibranch | 0.928 | 0.941 | 0.934 | 439 |
| **overall accuracy** | | | **92.5%** | 771 |

Confusion matrix on the test set:

| | predicted flatworm | predicted nudibranch |
|---|---|---|
| **actually flatworm** | 300 | 32 |
| **actually nudibranch** | 26 | 413 |

What changed the score:

| run | fine-tuned layers | test accuracy |
|---|---|---|
| frozen backbone only (val) | 0 | ~84% |
| run 1 | top 60, 6 epochs | 88.7% |
| run 2 (default now) | top 150, up to 16 epochs, early stopping | **92.5%** |

Training took about 15 minutes on a 4-core CPU.

### What is it looking at?

![Grad-CAM examples](docs/gradcam_examples.jpg)

The heat sits on the animal, not on the background, the diver's hand or the
watermark. For the striped flatworm (bottom left) the hot region follows the
**ruffled margin**, which is a real flatworm field mark.

The miss (bottom right) is a plain beige flatworm in a plastic tray. It has
no colour pattern and no visible margin ruffle, so the model fell back on
"blob-shaped = nudibranch". Most of the remaining errors are of this kind:
pale, featureless or out-of-focus animals.

Example photos are from iNaturalist under CC-BY. The photo ids are in the
captions, and each photo is at `https://www.inaturalist.org/photos/<id>`.

Ideas to push it further: more photos (`--per-class 6000`; there are 14k
research-grade flatworm sightings available), a bigger backbone
(EfficientNetV2-S), or higher resolution so the model can see rhinophores
more clearly.

## How to run

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

python fetch_data.py          # ~20 min: streams iNat metadata, downloads ~5k photos
python train.py               # ~15 min on a 4-core CPU; saves models/model.keras
python predict.py my_photo.jpg --explain
```

`--explain` saves a **Grad-CAM** heatmap (`my_photo_explained.jpg`) that shows
which parts of the picture drove the decision. Red means important.

## Files

| file | what it does |
|---|---|
| `fetch_data.py` | builds the dataset from iNaturalist open data |
| `train.py` | two-stage transfer learning, then evaluation on the held-out photographers |
| `predict.py` | classifies images or URLs, with an optional Grad-CAM heatmap |
| `models/metrics.json` | test accuracy, per-class precision/recall, confusion matrix |
