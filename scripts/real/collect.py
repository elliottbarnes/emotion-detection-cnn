"""Build a private CREMA-D feature cache. Downloads only the selected video clips."""
import argparse
import csv
import hashlib
import io
import os
import subprocess
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import numpy as np
from PIL import Image

from train import LINES, external

REVISION = "1658cd342dff90010aa843eaeebd53610a08b1dc"
VOTES_SHA = "774d9d759cb5caf2542758a39eca8c0f1d2777f9987ff5d5adf8066d192f377b"
ROOT = f"https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/{REVISION}/VideoFlash/"
LABELS = ("ANG", "DIS", "FEA", "HAP", "NEU", "SAD")
WORKER = Path(__file__).with_name("worker.mjs")


def plan(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != VOTES_SHA:
        raise ValueError("Expected the pinned CREMA-D tabulatedVotes.csv")
    rows = [r for r in csv.DictReader(io.StringIO(raw.decode("utf-8"))) if r[""].startswith("2")]
    actors = sorted({r["fileName"].split("_")[0] for r in rows},
                    key=lambda a: hashlib.sha256(("harbour-v1-" + a).encode()).digest())
    if len(rows) != 7442 or len(actors) != 91:
        raise ValueError("Unexpected face-only vote table")
    jobs = {}
    for row in rows:
        actor, line, emotion, strength = row["fileName"].split("_")
        if line not in LINES or (line == "IEO" and strength not in ("HI", "XX")):
            continue
        key = (actors.index(actor), line, LABELS.index(emotion))
        if key in jobs:
            raise ValueError("Duplicate clip")
        votes = [int(row[k]) for k in "ADFHNS"] + [0]
        jobs[key] = (ROOT + row["fileName"] + ".flv", votes)
    if len(jobs) != 91 * 24:
        raise ValueError("Incomplete clip selection")
    return sorted(jobs.items())


def tiles(url):
    with urllib.request.urlopen(url, timeout=22) as response:
        raw = response.read(3_000_001)
    if raw[:3] != b"FLV" or len(raw) > 3_000_000:
        raise ValueError("Expected a bounded FLV clip")
    with av.open(io.BytesIO(raw), mode="r", format="flv") as src:
        frames = []
        for frame in src.decode(video=0):
            if len(frames) >= 400 or not (1 <= frame.width <= 720 and 1 <= frame.height <= 576):
                raise ValueError("Unexpected clip dimensions or frame count")
            frames.append(frame)
        if not frames:
            raise ValueError("Empty video")
        for fraction in (.30, .50, .70):
            image = frames[round(fraction * (len(frames) - 1))].to_image()
            width, height = image.size
            side = min(width, height)
            x, y = (width - side) // 2, (height - side) // 2
            square = image.crop((x, y, x + side, y + side))
            yield square.resize((256, 256), Image.Resampling.BILINEAR).convert("RGBA").tobytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--votes", required=True, type=Path)
    parser.add_argument("--historical", required=True, type=Path)
    parser.add_argument("--vectors", required=True, type=external)
    parser.add_argument("--split", choices=("development", "test"), default="development")
    parser.add_argument("--check", action="store_true", help="Verify inputs without requesting videos")
    args = parser.parse_args()
    os.umask(0o077)
    jobs = [item for item in plan(args.votes) if (item[0][0] >= 71) == (args.split == "test")]
    command = ["node", str(WORKER), str(args.historical)]
    probe = subprocess.run(command, input=bytes(256 * 256 * 4), stdout=subprocess.PIPE, check=True)
    if probe.stdout != bytes(527 * 4):
        raise ValueError("Expected a blank frame to be rejected")
    print(f"Verified votes and runtime for {len(jobs)} {args.split} clips.", flush=True)
    if args.check:
        return
    args.vectors.mkdir(mode=0o700, parents=True, exist_ok=True)
    peers = threading.local()
    workers = []

    def process(item):
        (rank, line, intended), (url, votes) = item
        dest = args.vectors / f"{rank:02}-{line}-{intended}.npz"
        if dest.is_symlink():
            raise ValueError("Unexpected indirect sample")
        if dest.exists():
            with np.load(dest, allow_pickle=False) as cached:
                if not (np.array_equal(cached["votes"], votes) and cached["label"].item() == intended
                        and cached["frames"].shape == (3, 527)):
                    raise ValueError("Unexpected cached record")
            return
        if not hasattr(peers, "worker"):
            peers.worker = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            workers.append(peers.worker)
        worker = peers.worker
        for attempt in range(4):
            try:
                frames = list(tiles(url))
                break
            except (OSError, ValueError):
                if attempt == 3:
                    raise RuntimeError("Clip download or decoding failed. Resume using the same directory.") from None
                time.sleep(1 + 2 * attempt)
        records = []
        for frame in frames:
            worker.stdin.write(frame)
            worker.stdin.flush()
            data = worker.stdout.read(527 * 4)
            if len(data) != 527 * 4:
                raise RuntimeError("Worker stopped unexpectedly")
            records.append(np.frombuffer(data, dtype="<f4"))
        with tempfile.NamedTemporaryFile(dir=args.vectors, delete=False) as out:
            np.savez(out, frames=np.asarray(records), votes=np.asarray(votes), label=intended)
        Path(out.name).replace(dest)

    try:
        with ThreadPoolExecutor(max_workers=5) as pool:
            for count, _ in enumerate(pool.map(process, jobs), 1):
                if count % 200 == 0 or count == len(jobs):
                    print(f"{count}/{len(jobs)} complete", flush=True)
    finally:
        for worker in workers:
            worker.stdin.close()
            worker.wait(timeout=10)
            worker.stdout.close()


if __name__ == "__main__":
    main()
