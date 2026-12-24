import numpy as np

from neurosonic.data.lakh import LakhEntry, group_entries, hash_split, song_key, song_title
from neurosonic.data.neardup import NgramSets, best_matches


def test_version_suffix_and_key():
    assert song_title("Help Me Rhonda.2") == "Help Me Rhonda"
    assert song_title("Opus 3.14 Blues") == "Opus 3.14 Blues"     # only a trailing .N
    assert song_title("Song.12") == "Song"
    assert song_title("Mambo No.5") == "Mambo No.5"
    assert song_title("Mambo No.5.1") == "Mambo No.5"
    assert song_title("Stop.1") == "Stop"          # "op" only counts as a whole word
    assert song_title("Piano Man.2") == "Piano Man"
    assert song_title("Sonata Op.13") == "Sonata Op.13"
    assert song_key("The Beach Boys", "Help Me Rhonda.2") == song_key("the beach boys", "Help me, Rhonda")


def _e(path, artist, title):
    return LakhEntry(path * 4, path, artist, title)


def test_groups_versions_covers_and_identical_content():
    es = [_e("a", "Band", "Song.1"), _e("b", "Band", "Song"),            # versions
          _e("c", "Other", "Song"),                                     # cover, same title
          _e("d", "X", "Alpha"), _e("e", "Y", "Beta"),                  # identical content
          _e("f", "Z", "Gamma")]
    g = group_entries(es, {"d": "h1", "e": "h1"})
    assert g["a"] == g["b"] == g["c"]
    assert g["d"] == g["e"] != g["a"]
    assert g["f"] not in (g["a"], g["d"])


def test_hash_split_is_deterministic_and_balanced():
    keys = [f"artist{i}::song{i}" for i in range(20000)]
    a = [hash_split(k) for k in keys]
    assert a == [hash_split(k) for k in keys]
    frac = {s: a.count(s) / len(a) for s in ("train", "validation", "test")}
    assert abs(frac["train"] - 0.90) < 0.01 and abs(frac["test"] - 0.05) < 0.01


def test_near_duplicates_found_and_stopgrams_ignored():
    rng = np.random.default_rng(0)
    common = rng.integers(0, 2**40, 30)                     # in every file -> stop-grams
    songs = {f"s{i}": np.concatenate([rng.integers(0, 2**40, 200), common]) for i in range(60)}
    sets = NgramSets()
    for k, v in songs.items():
        sets.add(k, v)
    stop = sets.stopgrams(max_df=50)
    assert set(common) <= set(stop)
    query = np.concatenate([songs["s7"][:120], rng.integers(0, 2**40, 80), common])
    refs = {k: np.unique(v) for k, v in songs.items()}
    (m,) = best_matches({"q": np.unique(query)}, refs, stop)
    assert m.reference == "s7" and 0.55 < m.shared_fraction < 0.65   # 120 of 200 informative
    unrelated = best_matches({"u": np.unique(rng.integers(0, 2**40, 200))}, refs, stop)
    assert all(x.shared_fraction < 0.05 for x in unrelated)
