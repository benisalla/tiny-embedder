"""scripts/prepare_data.py on tiny synthetic samples (no download): every loader, the leak filter, the summary."""
import io
import json
import tarfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from conftest import load_script
from tiny_embedder.data import load_jsonl, write_jsonl


@pytest.fixture(scope="module")
def prep():
    return load_script("prepare_data")


def png(seed, w=50, h=40):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(np.random.RandomState(seed).randint(0, 255, (h, w, 3), dtype=np.uint8)).save(buf, "PNG")
    return buf.getvalue()


def wav(seconds=1.0, sr=22050, freq=440.0):
    import soundfile as sf
    t = np.arange(int(sr * seconds)) / sr
    buf = io.BytesIO()
    sf.write(buf, (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32), sr, format="WAV")
    return buf.getvalue()


def parquet(path, rows):
    pq.write_table(pa.Table.from_pylist(rows), path)
    return str(path)


# ---------------------------------------------------------------------------------------------- text
def test_leak_filter(prep, tmp_path):
    assert prep.norm_text("  Who wrote  HAMLET? ") == "who wrote hamlet"
    rows = [{"query": "who wrote hamlet?", "pos": "a", "neg": "b"}, {"query": "q2", "pos": "Test  Passage", "neg": "c"},
            {"query": "q3", "pos": "d", "neg": "test passage"}, {"query": "q4", "pos": "e", "neg": "f"}]
    path = tmp_path / "train_x.jsonl"
    write_jsonl(path, rows)
    kept, dropped = prep.filter_file(str(path), {"who wrote hamlet"}, {"test passage"})
    assert (kept, dropped) == (1, 3) and load_jsonl(path) == [rows[3]]


def test_held_out_text_reads_every_test_set(prep, tmp_path, monkeypatch):
    out = tmp_path / "text"
    prep.write_eval_set(str(out), "squad_dev", {"p0": "Paris is in France."}, {"q0": "Where is Paris?"}, {"q0": {"p0": 1}})
    marco = parquet(tmp_path / "v.parquet", [{"query": "what is bm25", "passages": {"passage_text": ["BM25 ranks."]}}])
    monkeypatch.setattr(prep, "hub_files", lambda repo, pattern: [marco])
    queries, passages = prep.held_out_text(str(out))
    assert {"where is paris", "what is bm25"} <= queries and {"paris is in france.", "bm25 ranks."} <= passages


def test_bm25_negatives(prep):
    passages = ["the cat sat on the mat", "a cat and a mat in a house", "dogs bark at night", "stock markets fell"]
    negs = prep.bm25_negatives(["cat mat", "dogs night", "stock markets"], passages, [0, 2, 3])
    assert negs[0] == 1  # the best wrong passage
    assert all(n != p for n, p in zip(negs, [0, 2, 3]))


def test_prepare_pairs_nq_like(prep, tmp_path, monkeypatch):
    rows = [{"query": f"who is person {i}", "answer": f"person {i} is a famous painter of {w}"}
            for i, w in enumerate(["rivers", "cats", "boats", "trees", "cities"] * 4)]
    f = parquet(tmp_path / "nq.parquet", rows + [rows[0]])  # a repeated question is kept once
    monkeypatch.setattr(prep, "hub_files", lambda repo, pattern: [f])
    out = tmp_path / "text"
    prep.prepare_pairs(str(out), "nq", "x/nq", "*.parquet", "query", "answer", n_val=5)
    train, val = load_jsonl(out / "train_nq.jsonl"), load_jsonl(out / "val_nq.jsonl")
    assert len(train) == 15 and len(val) == 5 and all(r["source"] == "nq" and r["neg"] != r["pos"] for r in train)
    g = parquet(tmp_path / "g.parquet", [{"question": f"how tall is tree {i}", "answer": f"tree {i} is {i} m"}
                                         for i in range(30)])
    monkeypatch.setattr(prep, "hub_files", lambda repo, pattern: [g])
    prep.prepare_pairs(str(out), "gooaq", "x/g", "*.parquet", "question", "answer", n=10, n_val=2)  # a seeded 10
    assert len(load_jsonl(out / "train_gooaq.jsonl")) == 8


# ---------------------------------------------------------------------------------------------- image
def test_coco_like_images_and_split(prep, tmp_path):
    rows = [{"image": {"bytes": png(i), "path": None}, "sentences_raw": [f"a dog {i} ", "a cat"], "cocoid": i,
             "filename": f"{i}.jpg"} for i in range(7)]
    f = parquet(tmp_path / "coco.parquet", rows)
    out = tmp_path / "image"
    out.mkdir()
    meta = lambda r: {"id": r["cocoid"], "captions": [c.strip() for c in r["sentences_raw"]]}  # noqa: E731
    got = prep.write_images(str(out), [f], "image", meta, lambda i: None if i == 3 else ("v" if i < 2 else "t"),
                            ["image", "sentences_raw", "cocoid", "filename"], workers=0, chunk=2)
    assert len(got["t"]) == 4 and len(got["v"]) == 2
    x = np.load(out / "t.npy", mmap_mode="r")
    assert x.shape == (4, 108, 108, 3) and x.dtype == np.uint8
    rows_t = load_jsonl(out / "t.jsonl")
    assert [r["id"] for r in rows_t] == [2, 4, 5, 6] and rows_t[0]["captions"] == ["a dog 2", "a cat"]
    assert [r["image"] for r in rows_t] == [0, 1, 2, 3]


def test_class_images_cifar_like(prep, tmp_path):
    rows = [{"img": {"bytes": png(i, 32, 32), "path": None}, "fine_label": i % 3} for i in range(6)]
    f = parquet(tmp_path / "c.parquet", rows)
    out = tmp_path / "image"
    out.mkdir()
    prep.prepare_class_images(str(out), "cifar100_train", [f], "img", "fine_label", ["apple", "aquarium fish", "crab"],
                              workers=0)
    r = load_jsonl(out / "cifar100_train.jsonl")
    assert [x["category"] for x in r[:3]] == ["apple", "aquarium fish", "crab"] and r[4]["label"] == 1
    assert np.load(out / "cifar100_train.npy").shape == (6, 108, 108, 3)


def test_tinyimagenet_names(prep, tmp_path, monkeypatch):
    d = tmp_path / "ti"
    d.mkdir()
    json.dump({"x": {"features": {"label": {"names": ["n01443537", "n02279972"]}}}}, open(d / "dataset_infos.json", "w"))
    (d / "classes.py").write_text('i2d = {\n "n01443537": "goldfish, Carassius auratus",\n "n02279972": "monarch, monarch butterfly"\n}\n')
    monkeypatch.setattr(prep, "hub_files", lambda repo, pattern: [str(d / pattern)])
    wnids, names = prep.class_names_tinyimagenet()
    assert wnids == ["n01443537", "n02279972"] and names == ["goldfish", "monarch butterfly"]


# ---------------------------------------------------------------------------------------------- audio
@pytest.mark.parametrize("source,row", [
    ("audiocaps", {"audio": {"bytes": wav(), "path": None}, "text": "A dog barks twice"}),
    ("macs", {"audio": {"bytes": wav(), "path": None}, "text": "people talking in a park"}),
    ("wavtext5k", {"audio": {"bytes": wav(), "path": None}, "text": "F",
                   "raw_text": ["Title: WavText5K", "Description: WavText5K collection consisting of 4525 audios",
                                "Audio_title: Alien Machine Gun", "Audio_description:  Laser gun pulses for sci-fi."]}),
    ("musiccaps", {"audio": {"bytes": wav(), "path": None}, "index": "-0Gj8-vB1q4.wav",
                   "caption": "A soft piano ballad.", "aspect_list": "['low quality', 'mellow piano']"}),
    ("songdescriber", {"path": {"bytes": wav(), "path": None}, "track_id": 7, "caption": "upbeat blues rock"}),
    ("fma", {"audio": {"bytes": wav(), "path": None}, "track_id": 9, "genre": 3}),
])
def test_audio_part_per_source(prep, tmp_path, source, row):
    second = dict(row)
    if source in ("audiocaps", "macs", "songdescriber"):
        second = {**row, "text": "a second caption of it", "caption": "a second caption of it"}  # same clip again
    broken = {**row, list(row)[0]: {"bytes": b"broken", "path": None}}
    broken.update({k: v for k, v in (("index", "zzz.wav"), ("track_id", 99)) if k in row})  # another clip
    f = parquet(tmp_path / "a.parquet", [row, second, broken])
    n, failed = prep._mel_part((source, f, str(tmp_path / "part")))
    rows = load_jsonl(tmp_path / "part.jsonl")
    mel = np.load(tmp_path / "part.npy")
    assert failed == 1 and mel.dtype == np.float16 and mel.shape[1] == 64
    assert rows[0]["frames"] == 101 == len(mel) and rows[1]["frames"] == 0  # the same audio is converted once
    if source == "wavtext5k":
        assert rows[0]["captions"] == ["Laser gun pulses for sci-fi.", "Alien Machine Gun"]
    if source == "musiccaps":
        assert rows[0]["id"] == "-0Gj8-vB1q4" and rows[0]["aspects"] == "low quality, mellow piano"
    if source == "fma":
        assert rows[0]["label"] == 3 and "captions" not in rows[0]
    out = tmp_path / "audio"
    out.mkdir()
    prep.join_parts(str(out), [str(tmp_path / "part")], lambda r: ("x", r), merge=True)
    joined = load_jsonl(out / "x.jsonl")
    assert len(joined) == 1 and joined[0]["offset"] == 0 and joined[0]["seconds"] == 1.01
    if source in ("audiocaps", "macs", "songdescriber"):
        assert len(joined[0]["captions"]) == 2  # both rows' captions, one clip
    assert np.load(out / "x_mel.npy").shape == (101, 64)


def test_join_parts_routes_and_drops(prep, tmp_path):
    for k in range(2):
        np.save(tmp_path / f"{k}.npy", np.full((30, 4), k, np.float16))
        write_jsonl(tmp_path / f"{k}.jsonl", [{"frames": 10, "id": f"{k}{j}", "captions": ["c"]} for j in range(3)])
    out = tmp_path / "audio"
    out.mkdir()
    prep.join_parts(str(out), [str(tmp_path / "0"), str(tmp_path / "1")],
                    lambda r: (None if r["id"] == "01" else ("test" if r["id"].startswith("1") else "train"), r))
    train, test = load_jsonl(out / "train.jsonl"), load_jsonl(out / "test.jsonl")
    assert [r["id"] for r in train] == ["00", "02"] and [r["offset"] for r in test] == [0, 10, 20]
    assert (np.load(out / "test_mel.npy") == 1).all() and np.load(out / "train_mel.npy").shape == (20, 4)


def test_gtzan_from_tar(prep, tmp_path):
    path = tmp_path / "genres.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        for g in ("rock", "hiphop"):
            for j in range(2):
                data = wav(0.5, 22050, 300 + 100 * j)
                info = tarfile.TarInfo(f"genres/{g}/{g}.0000{j}.wav")
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    out = tmp_path / "audio"
    out.mkdir()
    prep.prepare_gtzan(str(out), str(tmp_path / "raw"), workers=0, per_part=3, path=str(path))
    rows = load_jsonl(out / "gtzan.jsonl")
    assert len(rows) == 4 and {r["category"] for r in rows} == {"rock", "hip hop"}
    assert {r["label"] for r in rows if r["genre"] == "hiphop"} == {0}  # labels = sorted genre names


def test_fma_genres_and_musiccaps_meta(prep, tmp_path):
    p = tmp_path / "m.json"
    json.dump({"genres": ["Electronic", "Hip-Hop"], "genre_to_id": {"Electronic": 0, "Hip-Hop": 1}}, open(p, "w"))
    assert prep.fma_genres(str(p)) == {0: "Electronic", 1: "Hip-Hop"}
    m = prep.musiccaps_meta({"index": "abc.wav", "caption": " A  song. ", "aspect_list": "['rock', 'drums']"})
    assert m == {"id": "abc", "captions": ["A song."], "aspects": "rock, drums"}
    assert prep.clap_meta({"text": "x"}) is None  # one-word junk captions are dropped


def test_parse_only_and_summary(prep, tmp_path):
    assert prep.parse_only("image") == set(prep.IMAGE_SOURCES) and prep.parse_only("nq,gtzan") == {"nq", "gtzan"}
    assert prep.parse_only("image_search") == {"cifar10"}
    with pytest.raises(AssertionError):
        prep.parse_only("imagenet")
    d = tmp_path / "data"
    write_jsonl(d / "text" / "train.jsonl", [{"query": "q", "pos": "p", "neg": "n", "source": s}
                                             for s in ("msmarco", "msmarco", "squad")])
    write_jsonl(d / "image" / "coco_test.jsonl", [{"image": 0, "captions": ["a", "b"]}])
    np.save(d / "image" / "coco_test.npy", np.zeros((1, 108, 108, 3), np.uint8))
    write_jsonl(d / "audio" / "gtzan.jsonl", [{"offset": 0, "frames": 360000, "label": 0, "category": "rock"}])
    rows = {(r["source"], r["role"]): r for r in prep.summary(str(d))}
    assert rows[("msmarco", "train")]["rows"] == 2 and rows[("squad", "train")]["rows"] == 1
    assert rows[("coco", "test")]["captions"] == 2 and rows[("gtzan", "test")]["hours"] == 1.0
    assert json.load(open(d / "sources.json"))
