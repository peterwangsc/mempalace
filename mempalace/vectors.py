import hashlib
import io
from pathlib import Path

import numpy as np

from .palace import get_collection


def _key(document: str) -> bytes:
    return hashlib.sha256(document.encode()).digest()


def export(palace_path: str, source_files: list, out) -> int:
    col, keys, vecs = get_collection(palace_path, create=False), {}, []
    source_files = sorted({*source_files, *(str(Path(s)) for s in source_files)})
    for i in range(0, len(source_files), 100):
        r = col.get(
            where={"source_file": {"$in": source_files[i : i + 100]}},
            include=["documents", "embeddings"],
        )
        for d, v in zip(r.documents, r.embeddings or ()):
            k = _key(d)
            if k not in keys:
                keys[k] = len(vecs)
                vecs.append(v)
    buf = io.BytesIO()
    np.savez(
        buf,
        keys=np.frombuffer(b"".join(keys), np.uint8).reshape(-1, 32),
        vecs=np.asarray(vecs or np.zeros((0, 0)), np.float32),
    )
    out.write(buf.getvalue())
    return len(vecs)


def load(path: str) -> dict:
    z = np.load(path)
    return dict(zip(map(bytes, z["keys"]), z["vecs"]))


class Reuse:
    def __init__(self, collection, vectors: dict):
        self._col, self._vec, self.hits, self.misses = collection, vectors, 0, 0

    def __getattr__(self, name):
        return getattr(self._col, name)

    def upsert(self, *, documents, ids, metadatas=None, embeddings=None):
        if embeddings is not None:
            return self._col.upsert(
                documents=documents, ids=ids, metadatas=metadatas, embeddings=embeddings
            )
        found = [self._vec.get(_key(d)) for d in documents]
        for want in (True, False):
            idx = [i for i, v in enumerate(found) if (v is not None) == want]
            if not idx:
                continue

            def pick(xs, idx=idx):
                return None if xs is None else [xs[i] for i in idx]

            self._col.upsert(
                documents=pick(documents),
                ids=pick(ids),
                metadatas=pick(metadatas),
                embeddings=[found[i].tolist() for i in idx] if want else None,
            )
            if want:
                self.hits += len(idx)
            else:
                self.misses += len(idx)
