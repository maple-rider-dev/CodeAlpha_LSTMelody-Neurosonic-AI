"""License and attribution records for every supported dataset.

`verified` is True only once the license has been checked against the dataset's own files on disk,
or against its official page when the download ships no license file (the check is noted). Unverified
records are placeholders to be confirmed when the dataset is supplied.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class DatasetLicense:
    name: str
    version: str
    license: str
    commercial_use: bool | None   # None = unclear / must be checked
    share_alike: bool | None
    attribution: str
    citation: str
    url: str
    verified: bool
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


MAESTRO = DatasetLicense(
    name="MAESTRO",
    version="3.0.0",
    license="CC BY-NC-SA 4.0",
    commercial_use=False,
    share_alike=True,
    attribution=(
        "MAESTRO dataset by Google Magenta and the International Piano-e-Competition, "
        "used under CC BY-NC-SA 4.0."
    ),
    citation=(
        "Curtis Hawthorne, Andriy Stasyuk, Adam Roberts, Ian Simon, Cheng-Zhi Anna Huang, "
        "Sander Dieleman, Erich Elsen, Jesse Engel, and Douglas Eck. "
        "Enabling Factorized Piano Music Modeling and Generation with the MAESTRO Dataset. "
        "ICLR 2019."
    ),
    url="https://magenta.tensorflow.org/datasets/maestro",
    verified=True,  # LICENSE file in maestro-v3.0.0/ is CC BY-NC-SA 4.0 (checked 2026-12-24)
    notes="Models trained on MAESTRO and their outputs inherit non-commercial, share-alike terms.",
)

_PENDING = "Confirm license from the supplied files before use."

LAKH = DatasetLicense(
    "Lakh MIDI", "0.1", "CC BY 4.0 (dataset); underlying MIDI copyright varies", None, False,
    "Lakh MIDI Dataset by Colin Raffel.",
    "Colin Raffel. Learning-Based Methods for Comparing Sequences, with Applications to "
    "Audio-to-MIDI Alignment and Matching. PhD thesis, Columbia University, 2016.",
    "https://colinraffel.com/projects/lmd/",
    # The official page says the dataset "is distributed with a CC-BY 4.0 license" and asks users to
    # reference the page and the thesis (checked 2026-12-24). clean_midi.tar.gz has no license file.
    True,
    "Commercial use is left unclear on purpose: CC BY 4.0 covers the dataset, but the files are "
    "transcriptions of mostly copyrighted songs, and the page says per-file authorship cannot be "
    "attributed. Used here for non-commercial research only. Subset used: Clean MIDI "
    "(clean_midi.tar.gz, 234,283,029 bytes, SHA-256 de1bb64c...f8c33dc5, 17,257 files).",
)
GIANTMIDI = DatasetLicense(
    "GiantMIDI-Piano", "unknown", "See dataset terms", None, None,
    "GiantMIDI-Piano by ByteDance.",
    "Qiuqiang Kong, Bochen Li, Jitong Chen, and Yuxuan Wang. GiantMIDI-Piano: A Large-Scale MIDI "
    "Dataset for Classical Piano Music. TISMIR, 2022.",
    "https://github.com/bytedance/GiantMIDI-Piano", False, _PENDING,
)
POP909 = DatasetLicense(
    "POP909", "unknown", "See repository license", None, None,
    "POP909 dataset.",
    "Ziyu Wang, Ke Chen, Junyan Jiang, et al. POP909: A Pop-song Dataset for Music Arrangement "
    "Generation. ISMIR 2020.",
    "https://github.com/music-x-lab/POP909-Dataset", False, _PENDING,
)
SLAKH = DatasetLicense(
    "Slakh2100", "redux", "CC BY 4.0", True, False,
    "Slakh2100 by Mitsubishi Electric Research Laboratories (MERL).",
    "Ethan Manilow, Gordon Wichern, Prem Seetharaman, and Jonathan Le Roux. Cutting Music Source "
    "Separation Some Slakh: A Dataset to Study the Impact of Training Data Quality and Quantity. "
    "WASPAA 2019.",
    "http://www.slakh.com/", False, _PENDING + " Audio exceeds the 100 GB budget; MIDI only.",
)

REGISTRY: dict[str, DatasetLicense] = {
    "maestro": MAESTRO, "lakh": LAKH, "giantmidi": GIANTMIDI, "pop909": POP909, "slakh": SLAKH,
}
