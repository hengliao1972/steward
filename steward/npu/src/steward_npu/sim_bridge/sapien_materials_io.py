"""Private views of immutable, uncompressed SAPIEN scene archives."""

import mmap
import zipfile
import zlib

import numpy as np


def load_materials(path):
    """Validate each used NPY record before exposing it to the shader's packing threads."""
    with path.open("rb") as stream, zipfile.ZipFile(stream) as archive:
        # Views keep the mapping alive. Decal UV updates must never reach the scene cache.
        data = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_COPY)
        result = {}
        for info in archive.infolist():
            if not info.filename.endswith(".npy"):
                continue
            key = info.filename[:-4]
            if path.name == "template.npz" and key not in ("tb", "base", "uv") and not key.startswith("tex_"):
                continue
            with archive.open(info) as member:
                if info.compress_type != zipfile.ZIP_STORED or info.file_size != info.compress_size:
                    result[key] = np.load(member, allow_pickle=False)
                    continue
                # ZipFile.open validates the local header and positions its stream at the payload.
                start = stream.tell()
                data.seek(start)
                end = start + info.file_size
                if end > len(data) or zlib.crc32(memoryview(data)[start:end]) != info.CRC:
                    raise zipfile.BadZipFile(f"Corrupt material array {key}")
                if np.lib.format.read_magic(data) != (1, 0):
                    result[key] = np.load(member, allow_pickle=False)
                    continue
                shape, order, dtype = np.lib.format.read_array_header_1_0(data)
                if dtype.hasobject:
                    raise ValueError("Object arrays are not supported in SAPIEN materials")
                offset = data.tell()
                array = np.ndarray(shape, dtype, buffer=data, offset=offset, order="F" if order else "C")
                if offset + array.nbytes != end:
                    raise ValueError(f"Unexpected SAPIEN array size for {key}")
                result[key] = array
    return result


def stage_rows(decoded, pool):
    """Schedule row copies after source validation. No pool task waits for a child."""
    extra = decoded["lit_extra.npz"].result()
    template = decoded["template.npz"].result()
    n = len(template["base"])
    rows = np.empty((n, 24), np.float32)
    fields = (template["base"][:, :3], template["uv"].reshape(n, 6), extra["cn"].reshape(n, 9),
              *(extra[k].reshape(n, -1) for k in ("rough", "metal", "spec", "emis")))

    def copy(block):
        np.concatenate([field[block] for field in fields], axis=1, out=rows[block])

    return rows, [pool.submit(copy, slice(i, i + 131072)) for i in range(0, n, 131072)]
