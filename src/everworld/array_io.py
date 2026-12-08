"""Atomic, lossless NPZ files with a configurable CPU/compression tradeoff."""
import os
import tempfile
import zipfile
from pathlib import Path
import numpy as np


def save_rgbd(path, arrays, compression_level=1):
    if not 0 <= compression_level <= 9:
        raise ValueError('NPZ compression level must be between 0 and 9')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, suffix='.npz.tmp')
    try:
        with os.fdopen(fd, 'wb') as raw:
            with zipfile.ZipFile(raw, 'w', compression=zipfile.ZIP_DEFLATED,
                                 compresslevel=compression_level, allowZip64=True) as archive:
                for key, value in arrays.items():
                    with archive.open(key + '.npy', 'w', force_zip64=True) as member:
                        np.lib.format.write_array(member, np.asarray(value), allow_pickle=False)
            raw.flush()
            os.fsync(raw.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)
