"""Build an image dataset straight from iNaturalist's open data on AWS S3.

iNaturalist publishes its whole research database as gzipped CSVs in a
public S3 bucket (https://github.com/inaturalist/inaturalist-open-data).
This script:

  1. reads taxa.csv to find every species under each class's root taxon,
  2. streams observations.csv (~14 GB gz) keeping research-grade sightings
     of those taxa,
  3. streams photos.csv (~21 GB gz) keeping the first photo of each sighting,
  4. samples N photos per class and downloads the "medium" (~500px) JPEGs.

The two big files are never stored on disk: they are piped through
`gzip -dc | awk`, which is far faster than parsing them in Python.

Usage:
    python fetch_data.py                       # default: nudibranch vs flatworm
    python fetch_data.py --per-class 3000
    python fetch_data.py --classes "tardigrade=Tardigrada,rotifer=Rotifera"
"""

import argparse
import csv
import gzip
import hashlib
import os
import random
import shutil
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

BUCKET = "https://inaturalist-open-data.s3.amazonaws.com"
DEFAULT_CLASSES = "nudibranch=Nudibranchia,flatworm=Polycladida"


def download(url, dest):
    tmp = dest + ".part"
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    os.replace(tmp, dest)


def ensure_jpeg(path):
    """A few iNat uploads are PNG/GIF; re-encode them so every file is a real
    RGB JPEG (TensorFlow's loader chokes on animated GIFs and alpha channels)."""
    from PIL import Image
    with Image.open(path) as im:
        if im.format == "JPEG" and im.mode == "RGB":
            return
        rgb = im.convert("RGB")
    rgb.save(path, "JPEG", quality=92)


def fetch_range(url, start, end, tries=5):
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if len(data) == end - start + 1:
                return data
        except Exception as e:
            if attempt == tries - 1:
                raise
            print(f"  retrying bytes {start}-{end}: {e}")
            time.sleep(2 ** attempt)
    raise IOError(f"short read for bytes {start}-{end}")


def stream_filter(url, awk_program, keys_file, out_path, chunk=32 << 20, workers=8):
    """Equivalent to `curl URL | gzip -dc | awk program keys_file - > out_path`,
    but downloads with several parallel HTTP range requests (one S3 connection
    tops out at a few MB/s here; eight together are ~50x faster)."""
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
        size = int(r.headers["Content-Length"])
    ranges = [(s, min(s + chunk, size) - 1) for s in range(0, size, chunk)]
    with open(out_path, "w") as out:
        gz = subprocess.Popen(["gzip", "-dc"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        awk = subprocess.Popen(["awk", "-F", "\t", "-v", "OFS=\t", awk_program, keys_file, "-"],
                               stdin=gz.stdout, stdout=out)
        gz.stdout.close()
        t0 = time.time()
        with ThreadPoolExecutor(workers) as ex:
            pending = {}
            nxt = 0
            for i in range(min(workers * 2, len(ranges))):
                pending[i] = ex.submit(fetch_range, url, *ranges[i])
            sub = len(pending)
            while nxt < len(ranges):
                data = pending.pop(nxt).result()  # write chunks to gzip strictly in order
                if sub < len(ranges):
                    pending[sub] = ex.submit(fetch_range, url, *ranges[sub])
                    sub += 1
                gz.stdin.write(data)
                nxt += 1
                if nxt % 40 == 0 or nxt == len(ranges):
                    done = ranges[nxt - 1][1] + 1
                    print(f"  {done / 1e9:.1f}/{size / 1e9:.1f} GB  "
                          f"({done / 1e6 / (time.time() - t0):.0f} MB/s)", flush=True)
        gz.stdin.close()
        rc = (awk.wait(), gz.wait())
    if any(rc):
        sys.exit(f"streaming {url} failed (awk, gzip exit codes = {rc})")


def find_taxa(taxa_path, classes):
    """Map every taxon id at or below each class root to that class name."""
    roots = {}  # root name -> class label
    for label, name in classes.items():
        roots[name] = label
    rows, root_ids = [], {}
    with gzip.open(taxa_path, "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            rows.append((r["taxon_id"], r["ancestry"]))
            if r["name"] in roots and r["active"] == "true" and r["rank"] not in ("species", "subspecies"):
                root_ids[r["taxon_id"]] = roots[r["name"]]
    missing = set(roots) - {n for n in roots if roots[n] in root_ids.values()}
    if missing:
        sys.exit(f"could not find taxa: {missing}")
    mapping = {}
    for tid, ancestry in rows:
        if tid in root_ids:
            mapping[tid] = root_ids[tid]
            continue
        for a in ancestry.split("/"):
            if a in root_ids:
                mapping[tid] = root_ids[a]
                break
    return mapping


def split_for(observer_id):
    """Deterministic split by photographer, so the test set has people/cameras
    the model has never seen (stops it 'cheating' by recognising a diver's setup)."""
    h = int(hashlib.md5(observer_id.encode()).hexdigest(), 16) % 100
    return "test" if h < 15 else "val" if h < 30 else "train"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--classes", default=DEFAULT_CLASSES,
                   help="comma list of label=iNaturalistTaxonName (default: %(default)s)")
    p.add_argument("--per-class", type=int, default=2500, help="images to download per class")
    p.add_argument("--out", default="data")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    classes = dict(kv.split("=", 1) for kv in args.classes.split(","))
    meta = os.path.join(args.out, "meta")
    os.makedirs(meta, exist_ok=True)

    # 1. taxonomy ---------------------------------------------------------
    taxa_gz = os.path.join(meta, "taxa.csv.gz")
    if not os.path.exists(taxa_gz):
        print("downloading taxa.csv.gz ...")
        download(f"{BUCKET}/taxa.csv.gz", taxa_gz)
    mapping = find_taxa(taxa_gz, classes)
    taxa_keys = os.path.join(meta, "taxa_keys.tsv")
    with open(taxa_keys, "w") as f:
        for tid, label in mapping.items():
            f.write(f"{tid}\t{label}\n")
    counts = defaultdict(int)
    for label in mapping.values():
        counts[label] += 1
    print("taxa per class:", dict(counts))

    # 2. observations ------------------------------------------------------
    # columns: observation_uuid observer_id lat lon pos_acc taxon_id quality_grade ...
    obs_out = os.path.join(meta, "observations.tsv")
    if not os.path.exists(obs_out):
        print("streaming observations.csv.gz (~14 GB, a few minutes) ...")
        prog = 'NR==FNR {t[$1]=$2; next} ($6 in t) && $7=="research" {print $1, $2, $6, t[$6]}'
        stream_filter(f"{BUCKET}/observations.csv.gz", prog, taxa_keys, obs_out + ".part")
        os.replace(obs_out + ".part", obs_out)

    # 3. photos ------------------------------------------------------------
    # columns: photo_uuid photo_id observation_uuid observer_id extension license width height position
    photos_out = os.path.join(meta, "photos.tsv")
    if not os.path.exists(photos_out):
        print("streaming photos.csv.gz (~21 GB, a few minutes) ...")
        prog = ('NR==FNR {o[$1]=$4; next} ($3 in o) && $9=="0" '
                '{print $2, $3, $4, $5, $6, o[$3]}')
        stream_filter(f"{BUCKET}/photos.csv.gz", prog, obs_out, photos_out + ".part")
        os.replace(photos_out + ".part", photos_out)

    # 4. sample + download --------------------------------------------------
    by_class = defaultdict(list)
    with open(photos_out) as f:
        for line in f:
            photo_id, obs_uuid, observer, ext, license_, label = line.rstrip("\n").split("\t")
            by_class[label].append((photo_id, obs_uuid, observer, ext, license_))
    print("research-grade photos available:", {k: len(v) for k, v in by_class.items()})

    rng = random.Random(args.seed)
    jobs = []
    for label, items in by_class.items():
        items.sort()
        rng.shuffle(items)
        # cap any one photographer at 2% of a class so prolific divers don't dominate
        cap = max(5, args.per_class // 50)
        per_observer, chosen = defaultdict(int), []
        for it in items:
            if per_observer[it[2]] < cap:
                per_observer[it[2]] += 1
                chosen.append(it)
            if len(chosen) == args.per_class:
                break
        for it in chosen:
            jobs.append((label, *it))

    manifest = os.path.join(args.out, "manifest.csv")
    ok_rows = []

    def fetch(job):
        label, photo_id, obs_uuid, observer, ext, license_ = job
        split = split_for(observer)
        d = os.path.join(args.out, split, label)
        os.makedirs(d, exist_ok=True)
        dest = os.path.join(d, f"{photo_id}.jpg")
        if not os.path.exists(dest):
            download(f"{BUCKET}/photos/{photo_id}/medium.{ext}", dest)
            ensure_jpeg(dest)
        return {"path": os.path.relpath(dest, args.out), "label": label, "split": split,
                "photo_id": photo_id, "observer_id": observer, "license": license_,
                "source": f"https://www.inaturalist.org/photos/{photo_id}"}

    print(f"downloading {len(jobs)} images ...")
    with ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(fetch, j) for j in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                ok_rows.append(fut.result())
            except Exception as e:  # deleted photos etc.
                print("  skip:", e)
            if i % 500 == 0:
                print(f"  {i}/{len(jobs)}")

    ok_rows.sort(key=lambda r: r["path"])
    with open(manifest, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ok_rows[0]))
        w.writeheader()
        w.writerows(ok_rows)
    summary = defaultdict(int)
    for r in ok_rows:
        summary[(r["split"], r["label"])] += 1
    print("done:", dict(sorted(summary.items())))
    print(f"attribution for every image is in {manifest}")


if __name__ == "__main__":
    main()
