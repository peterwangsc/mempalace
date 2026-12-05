import io

import numpy as np

from mempalace import vectors


class FakeCol:
    def __init__(self):
        self.calls = []

    def upsert(self, *, documents, ids, metadatas=None, embeddings=None):
        self.calls.append((documents, ids, metadatas, embeddings))


def test_reuse_splits_hits_from_misses():
    col = FakeCol()
    r = vectors.Reuse(col, {vectors._key("a"): np.array([1.0, 0.0], np.float32)})
    r.upsert(documents=["a", "b"], ids=["1", "2"], metadatas=[{"m": 1}, {"m": 2}])
    assert col.calls == [
        (["a"], ["1"], [{"m": 1}], [[1.0, 0.0]]),
        (["b"], ["2"], [{"m": 2}], None),
    ]
    assert (r.hits, r.misses) == (1, 1)


def test_export_round_trips_and_handles_no_match(monkeypatch, tmp_path):
    class Col:
        def get(self, where, include):
            hit = "/x.jsonl" in where["source_file"]["$in"]
            return type(
                "R", (), {"documents": ["a", "a"] * hit, "embeddings": [[1.0, 2.0]] * 2 * hit}
            )

    monkeypatch.setattr(vectors, "get_collection", lambda *a, **k: Col())
    for src, n in ((["/x.jsonl"], 1), (["/y.jsonl"], 0)):
        buf = io.BytesIO()
        assert vectors.export("p", src, buf) == n
        (tmp_path / "v.npz").write_bytes(buf.getvalue())
        got = vectors.load(str(tmp_path / "v.npz"))
        assert {k: v.tolist() for k, v in got.items()} == (
            {vectors._key("a"): [1.0, 2.0]} if n else {}
        )
