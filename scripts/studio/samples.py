"""Feed the pinned synthetic poses to the same code used by the worker."""
import csv
import hashlib
import io
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

from stage import stage


def main():
    out = stage()
    source = out / "dataset"
    script = Path(__file__).with_name("sample.mjs")
    with (source / "manifest.csv").open(encoding="utf-8", newline="") as manifest:
        entries = list(csv.DictReader(manifest))
    if len(entries) != 210:
        raise ValueError("The synthetic set must be complete")
    # Pass frames through a pipe. Keep only the fit inputs from a complete run.
    with tempfile.TemporaryFile(dir=out) as output:
        with subprocess.Popen(["node", str(script), str(out)], stdin=subprocess.PIPE, stdout=output) as child:
            for entry in entries:
                key = entry["subject"] + "-" + entry["label"]
                path = (source / entry["path"]).resolve()
                if path != source / "images" / (key + ".png"):
                    raise ValueError("Unexpected sample path")
                data = path.read_bytes()
                if hashlib.sha256(data).hexdigest() != entry["sha256"]:
                    raise ValueError("Changed sample")
                with Image.open(io.BytesIO(data), formats=["PNG"]) as image:
                    if image.size != (320, 320) or image.mode != "RGB":
                        raise ValueError("Unexpected sample format")
                    rgba = image.convert("RGBA").resize((256, 256), Image.Resampling.BILINEAR)
                child.stdin.write((key + ":").encode("ascii"))
                child.stdin.write(rgba.tobytes())
            child.stdin.close()
            if child.wait():
                raise RuntimeError("Synthetic feature extraction failed")
        output.seek(0)
        target = out / "embeddings.json"
        if target.is_symlink():
            raise ValueError("Refusing an indirect output path")
        target.write_bytes(output.read())


if __name__ == "__main__":
    main()
