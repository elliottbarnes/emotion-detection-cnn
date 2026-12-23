"""Acquire a balanced, synthetic-only UIBVFEDPlus-Light sample. See README.md."""
import csv
import hashlib
import io
import struct
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from urllib.request import HTTPRedirectHandler, Request, build_opener
from zipfile import ZipFile

import numpy as np
from PIL import Image

from stage import stage

ROOT = stage() / "dataset"
URL = 'https://zenodo.org/records/10377462/files/AboveLight.zip?download=1'
SIZE = 7057124322
INDEX_HASH = '642a987bf7685084f716f6f1fc1a6bd7854182bf6422dea9f6afec2c869ede1b'
SUBJECTS = [f'{1 + i * 10 // 3:03d}' for i in range(30)]
POSES = {
    'happy': ('JOY', 'SmilingOpenMouthed'), 'neutral': ('NEUTRAL', 'Neutral'),
    'sad': ('SADNESS', 'Sad'), 'fearful': ('FEAR', 'Afraid'),
    'surprised': ('SURPRISE', 'Surprise'), 'angry': ('ANGER', 'Mad'),
    'disgust': ('DISGUST', 'Disgust')
}

# Bound every request and never follow redirects or read the full archive.
lock = Lock()
next_request = 0.0
remaining = 490_000_000


class DirectOnly(HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise ValueError('Unexpected redirect')


def download(offset, size):
    global next_request, remaining
    if not 0 <= offset < offset + size <= SIZE or size > 3_500_000:
        raise ValueError('Unexpected range')
    with lock:
        if remaining < size:
            raise ValueError('Download budget exhausted')
        remaining -= size
        time.sleep(max(0, next_request - time.monotonic()))
        next_request = time.monotonic() + 0.7
    span = f'{offset}-{offset + size - 1}'
    request = Request(URL, headers={'Range': 'bytes=' + span, 'Accept-Encoding': 'identity'})
    with build_opener(DirectOnly).open(request, timeout=40) as response:
        if response.status != 206 or response.headers.get('Content-Range') != f'bytes {span}/{SIZE}':
            raise ValueError('Expected a partial ZIP response')
        data = response.read(size + 1)
    if len(data) != size:
        raise ValueError('Incomplete range')
    return data


class Index(io.BytesIO):
    """Let ZipFile read this ZIP64 central directory at its real offsets."""
    start = SIZE - 2**20

    def tell(self):
        return super().tell() + self.start

    def seek(self, n, whence=0):
        return super().seek(n if whence else n - self.start, whence) + self.start


def entries():
    data = download(Index.start, SIZE - Index.start)
    if hashlib.sha256(data).hexdigest() != INDEX_HASH:
        raise ValueError('The archive has changed')
    with ZipFile(Index(data)) as z:
        for subject in SUBJECTS:
            low = ((int(subject) - 1) // 20) * 20 + 1
            group = f'AboveLight/UIBVFEDPlus{low:03d}_{low + 19:03d}'
            for label, (folder, pose) in POSES.items():
                item = z.getinfo(f'{group}/{folder}/Char{subject}_Unity_{pose}.png')
                yield subject, label, pose, item


def process(job):
    subject, label, pose, item = job
    path = f'images/{subject}-{label}.png'
    dest = ROOT / path
    if not dest.exists():
        if item.compress_type != 8 or not 0 < item.file_size <= 3_500_000:
            raise ValueError('Unexpected PNG entry')
        chunk = download(item.header_offset, item.compress_size + 512)
        name_len, extra_len = struct.unpack_from('<HH', chunk, 26)
        start = 30 + name_len + extra_len
        if chunk[:4] != b'PK\x03\x04' or chunk[30:30+name_len] != item.filename.encode() or start > 512:
            raise ValueError('Invalid local file header')
        decoder = zlib.decompressobj(-15)
        data = decoder.decompress(chunk[start:start+item.compress_size], item.file_size + 1)
        if not decoder.eof or len(data) != item.file_size or zlib.crc32(data) != item.CRC:
            raise ValueError('Damaged PNG payload')
        with Image.open(io.BytesIO(data), formats=['PNG']) as image:
            if image.size != (1080, 1920) or image.mode != 'RGB':
                raise ValueError('Unexpected source image')
            scaled = image.resize((180, 320), Image.Resampling.LANCZOS)
            square = np.pad(np.asarray(scaled), ((0, 0), (70, 70), (0, 0)), mode='edge')
            temp = dest.with_suffix('.part')
            Image.fromarray(square).save(temp, format='PNG')
            temp.replace(dest)
    with Image.open(dest, formats=['PNG']) as image:
        if image.size != (320, 320) or image.mode != 'RGB':
            raise ValueError('Invalid output')
        image.verify()
    return [path, subject, label, pose, item.filename, f'{item.CRC:08x}', hashlib.sha256(dest.read_bytes()).hexdigest()]


def main():
    (ROOT / 'images').mkdir(parents=True, exist_ok=True)
    jobs = list(entries())
    manifest = ROOT / 'manifest.csv'
    temp = ROOT / 'manifest.csv.part'
    with temp.open('w', newline='', encoding='utf-8') as file, ThreadPoolExecutor(3) as pool:
        writer = csv.writer(file, lineterminator='\n')
        writer.writerow(['path', 'subject', 'label', 'pose', 'source_path', 'source_crc32', 'sha256'])
        for number, row in enumerate(pool.map(process, jobs), 1):
            writer.writerow(row)
            if number % 7 == 0:
                file.flush()
                print(f'{number} of {len(jobs)} ready', flush=True)
    temp.replace(manifest)


if __name__ == '__main__':
    main()
