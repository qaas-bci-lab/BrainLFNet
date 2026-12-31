"""Resolve the two ROAST v4.0 resources used for head preparation."""
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import urlopen

ROAST_URL = (
    "https://raw.githubusercontent.com/andypotatohy/roast/"
    "5d71b76183e75debdb19a5dd8e233aa6c9fe5ece"
)
# Original byte counts and SHA-256 values from the pinned ROAST release.
ROAST_FILES = {
    "eTPM.nii": (83795272, "cdbc0543f28e7b3ae625b4074ba5cae816deae86e8ad7bb8a3b8f670f916da59"),
    "capInfo.xlsx": (40989, "b5740fe4b0ecf3b7b25d76800a7f3efad42e142ec228739ab638d6bcb8fca38e"),
}


def _valid(path, size, expected):
    if not path.is_file() or path.stat().st_size != size:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == expected


def _download(path, size, expected):
    print(f"Downloading {path.name} from ROAST v4.0 into {path.parent}", flush=True)
    # Keep partial files out of the cache and on the same filesystem for atomic replacement.
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        try:
            with urlopen(f"{ROAST_URL}/{path.name}", timeout=60) as response, staged.open(
                "wb"
            ) as out:
                while block := response.read(1024 * 1024):
                    if out.tell() + len(block) > size:
                        raise ValueError(f"Oversized ROAST resource: {path.name}")
                    out.write(block)
        except (URLError, TimeoutError) as error:
            raise RuntimeError(
                f"Could not download {path.name}. Retry or supply both ROAST v4.0 files "
                "using --roast-dir. See PREPROCESSING.md."
            ) from error
        if not _valid(staged, size, expected):
            raise ValueError(f"ROAST resource failed size or SHA-256 verification: {path.name}")
        staged.replace(path)


def resolve_resources(roast_dir=None):
    """Use an explicit read-only directory or the verified per-user nnU-Net cache."""
    if roast_dir is None:
        root = os.environ.get("BRAINLFNET_CACHE_DIR") or Path.home() / ".cache" / "brainlfnet"
        folder = Path(root).expanduser().resolve() / "roast-v4.0"
        folder.mkdir(parents=True, exist_ok=True)
    else:
        folder = Path(roast_dir).expanduser().resolve()
    for name, (size, digest) in ROAST_FILES.items():
        path = folder / name
        if _valid(path, size, digest):
            continue
        if roast_dir is not None:
            if not path.is_file():
                raise FileNotFoundError(path)
            raise ValueError(f"Unexpected ROAST resource: {path}. See PREPROCESSING.md")
        _download(path, size, digest)
    return folder
