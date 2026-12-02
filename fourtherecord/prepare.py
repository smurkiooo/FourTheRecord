"""Select a training cohort and write chronological splits and a shared catalog."""

import hashlib
import json
import sqlite3
import struct
from array import array
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .download import AUDIO, LISTENS, RAW, REVISION

DAY = 86400
OUTPUT = Path("artifacts/prepared")


def windows(end):
    test = end - 14 * DAY
    valid_end = test - 1800
    valid = valid_end - 14 * DAY
    train_end = valid - 1800
    return {"train": (train_end - 120 * DAY, train_end),
            "validation": (valid, valid_end), "test": (test, end)}


def cohort(source, start, stop, limit):
    users = set()
    for batch in source.iter_batches(columns=["uid", "timestamp"]):
        uid, ts = (column.to_numpy() for column in batch.columns)
        users.update(np.unique(uid[(ts >= start) & (ts < stop)]).tolist())

    def priority(uid):
        key = struct.pack("<QQ", 107, uid)
        return hashlib.blake2b(key, digest_size=16).digest(), uid

    return pa.array(sorted(users, key=priority)[:limit], type=pa.uint32())


def positive_rows(source, users, first, batch_size):
    columns = ["uid", "timestamp", "item_id", "played_ratio_pct"]
    for batch in source.iter_batches(columns=columns, batch_size=batch_size):
        mask = pc.and_(pc.is_in(batch.column(0), value_set=users),
                       pc.greater_equal(batch.column(1), first))
        batch = batch.filter(mask)
        batch = batch.filter(pc.greater_equal(batch.column(3), 50))
        yield from zip(*(col.to_pylist() for col in batch.columns[:3]))


def clean_events(source, users, first, batch_size):
    buffers = [array("I") for _ in range(3)]
    previous = None
    rows = positive_rows(source, users, first, batch_size)
    for key, group in groupby(rows, key=lambda row: row[:2]):
        if previous is not None and key <= previous:
            raise ValueError("Expected listens sorted by uid and timestamp")
        previous = key
        items = {row[2] for row in group}
        if len(items) == 1:
            for buf, value in zip(buffers, (*key, items.pop())):
                buf.append(value)
    return pa.table(dict(zip(("uid", "timestamp", "item_id"),
                             (pa.array(b, type=pa.uint32()) for b in buffers))))


def catalog(audio_path, counts, limit, temp):
    # Keep candidate vectors on disk until duplicates and frequencies are known.
    eligible = pa.array(list(counts), type=pa.uint32())
    source = pq.ParquetFile(audio_path)
    dimension = None
    db = sqlite3.connect(temp / "vectors.sqlite")
    try:
        db.execute("CREATE TABLE vectors (item INTEGER PRIMARY KEY, freq INTEGER, vec BLOB)")
        for batch in source.iter_batches(columns=["item_id", "normalized_embed"], batch_size=8192):
            matches = batch.filter(pc.is_in(batch.column(0), value_set=eligible))
            records = []
            for item, vector in zip(matches.column(0).to_pylist(), matches.column(1)):
                if not vector.is_valid:
                    continue
                x = vector.values.to_numpy(zero_copy_only=False).astype(np.float32)
                norm = np.linalg.norm(x)
                if not np.isfinite(norm) or norm == 0:
                    continue
                if dimension is None:
                    dimension = x.size
                if x.size == dimension:
                    records.append((item, counts[item], x.tobytes()))
            db.executemany("""INSERT INTO vectors VALUES (?, ?, ?)
                ON CONFLICT(item) DO UPDATE SET vec=NULL
                WHERE vectors.vec IS NOT excluded.vec""", records)
        rows = db.execute("""SELECT item, vec FROM
            (SELECT item, vec FROM vectors WHERE vec IS NOT NULL
             ORDER BY freq DESC, item LIMIT ?) ORDER BY item""", (limit,))
        ids, vectors = [], []
        for item, blob in rows:
            ids.append(item)
            vectors.append(np.frombuffer(blob, dtype=np.float32))
    finally:
        db.close()
    if not ids:
        raise ValueError("No training tracks have valid audio vectors")
    audio = np.stack(vectors)
    audio /= np.linalg.norm(audio, axis=1, keepdims=True)
    return np.asarray(ids, dtype=np.uint32), audio


def prepare(raw=RAW, output=OUTPUT, user_limit=None, track_limit=30000, batch_size=32768):
    if output.exists():
        raise FileExistsError(f"Move {output} before preparing another dataset")
    source = pq.ParquetFile(raw / LISTENS)
    maxima = (pc.max(b.column(0)).as_py() for b in source.iter_batches(columns=["timestamp"]))
    latest = max((t for t in maxima if t is not None), default=None)
    if latest is None:
        raise ValueError("The listens file contains no timestamps")
    splits = windows(latest + 5)
    users = cohort(source, *splits["train"], user_limit)
    events = clean_events(source, users, splits["train"][0], batch_size)
    ts = events["timestamp"]

    def interval(start, stop):
        return events.filter(pc.and_(pc.greater_equal(ts, start), pc.less(ts, stop)))

    frequencies = pc.value_counts(interval(*splits["train"])["item_id"])
    counts = dict(zip(frequencies.field("values").to_pylist(), frequencies.field("counts").to_pylist()))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        temp = Path(work)
        ids, audio = catalog(raw / AUDIO, counts, track_limit, temp)
        stage = temp / "prepared"
        stage.mkdir()
        np.save(stage / "item_ids.npy", ids)
        np.save(stage / "audio.npy", audio)
        sizes = {}
        for name, bounds in splits.items():
            rows = interval(*bounds)
            selected = rows.filter(pc.is_in(rows["item_id"], value_set=pa.array(ids)))
            pq.write_table(selected, stage / f"{name}.parquet")
            sizes[name] = {
                "positive_events": len(rows), "catalog_events": len(selected),
                "positive_listeners": pc.count_distinct(rows["uid"]).as_py(),
                "catalog_listeners": pc.count_distinct(selected["uid"]).as_py(),
            }
        manifest = {"revision": REVISION, "windows": splits, "users": len(users),
                    "tracks": len(ids), "events": sizes}
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(output)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    prepare()
