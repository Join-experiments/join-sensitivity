"""Prepare the public inputs for the path and cycle experiments."""

import argparse

from hashlib import sha256
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import ZipFile
import gzip
import random
import ssl
import tempfile

SEED = 64741
SNAP = "https://snap.stanford.edu/data/"
SOURCES = {
    "Email": (
        SNAP + "email-Eu-core.txt.gz",
        1005,
        25571,
        "4b47acdb80197b085fe63c819c357ae488131ee904ed93d1b219a68b0f9e245f",
    ),
    "Facebook": (
        SNAP + "facebook_combined.txt.gz",
        4039,
        88234,
        "125e84db872eeba443d270c70315c256b0af43a502fcfe51f50621166ad035d7",
    ),
    "GrQc": (
        SNAP + "ca-GrQc.txt.gz",
        5242,
        14496,
        "a254442cdf5d684712578b630c2e0d7543518ab154ef2341cabb607572ce7230",
    ),
    "MovieLens": (
        "https://files.grouplens.org/datasets/movielens/ml-100k.zip",
        943,
        100000,
        "50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229",
    ),
    "Gnutella": (
        SNAP + "p2p-Gnutella08.txt.gz",
        6301,
        20777,
        "cb3019062be21e55b03f19a73e88edf34693bafb68ae581621cc7a037fa604a9",
    ),
    "HepTh": (
        SNAP + "ca-HepTh.txt.gz",
        9877,
        25998,
        "7235c7e11887f8a32dfd03a3aa0c77efdf89d41591a959c7d6e4ca11b1299bb5",
    ),
}


def download(url):
    def read(context):
        with urlopen(url, timeout=90, context=context) as response:
            if not response.geturl().startswith("https://"):
                raise ValueError("Refusing a non-HTTPS redirect")
            return response.read(10_000_000)

    try:
        return read(ssl.create_default_context())
    except URLError as exc:
        if not isinstance(exc.reason, ssl.SSLCertVerificationError):
            raise
        try:
            import certifi
        except ImportError:
            raise RuntimeError(
                "Certificate chain untrusted. Install certifi or supply the "
                "archive in the data directory."
            ) from exc
        return read(ssl.create_default_context(cafile=certifi.where()))


def archive(name, folder, offline):
    url, _, _, expected = SOURCES[name]
    path = folder / url.rsplit("/", 1)[-1]
    if path.is_file():
        if path.stat().st_size > 10_000_000 or sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected SHA-256 for {path}. Check the source file.")
        return path
    if offline:
        raise FileNotFoundError(f"Offline input missing: {path}")
    folder.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url}", flush=True)
    data = download(url)
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Download hash mismatch for {url}")
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as tmp:
        tmp.write(data)
    Path(tmp.name).replace(path)
    return path


def inputs(name, path):
    _, n, m, _ = SOURCES[name]
    if name == "MovieLens":
        with ZipFile(path) as z:
            users = [
                line.split("|")
                for line in z.read("ml-100k/u.user").decode("latin1").splitlines()
                if line
            ]
            rows = [
                tuple(map(int, line.split()))
                for line in z.read("ml-100k/u.data").splitlines()
                if line.strip()
            ]
        ids = {int(p[0]) for p in users}
        if (
            len(users) != n
            or ids != set(range(1, n + 1))
            or len(rows) != m
            or len({(u, i) for u, i, _, _ in rows}) != m
            or len({i for _, i, _, _ in rows}) != 1682
            or any(u not in ids or not 1 <= r <= 5 for u, i, r, t in rows)
        ):
            raise ValueError("MovieLens counts, keys or ratings failed validation")
        f = {(p[3], int(p[0])) for p in users}
        t = {(int(p[0]), int(p[1]) // 10) for p in users}
        for high, low in ((4, 2), (5, 1)):
            yield (
                f"hi{high}_lo{low}",
                [
                    f,
                    {(u, i) for u, i, r, _ in rows if r >= high},
                    {(i, u) for u, i, r, _ in rows if r <= low},
                    t,
                ],
            )
        return

    with gzip.open(path, "rt", encoding="ascii") as f:
        edges = {
            tuple(map(int, line.split()))
            for line in f
            if line.strip() and not line.startswith("#")
        }
    if len({v for edge in edges for v in edge}) != n:
        raise ValueError(f"{name} vertex count mismatch")
    if name not in {"Email", "Gnutella"}:
        edges = {(min(a, b), max(a, b)) for a, b in edges}
    if len(edges) != m:
        raise ValueError(f"{name} edge count mismatch")
    if name not in {"Email", "Gnutella"}:
        edges = edges | {(b, a) for a, b in edges}
    arcs = sorted(edges)
    yield "copies", [set(arcs) for _ in range(4)]
    rng = random.Random(SEED)
    parts = [set() for _ in range(4)]
    for arc in arcs:
        parts[rng.randrange(4)].add(arc)
    yield "split", parts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Directory for the six source archives")
    args = parser.parse_args()
    for name in SOURCES:
        print(archive(name, args.folder, offline=False))
