"""miditok-backed tokenizers (REMI, TSD) behind the MusicTokenizer interface.

Pre-processing applied before encoding (and recorded in the tokenizer config):

* sustain pedal folded into note durations (a note released while the pedal is down keeps
  sounding until the pedal lifts or the same pitch is re-struck), then pedal events dropped;
* drum tracks dropped; all remaining notes merged into one piano track.

MAESTRO note: every file carries placeholder 120 qpm / 4/4 metadata (they are performance
captures), so the beat grid is a fixed absolute-time grid: 1 beat = 0.5 s, 1 "bar" = 2 s.
Tempo and time-signature tokens are therefore disabled.
"""

from __future__ import annotations

import bisect
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import miditok
import symusic

from .base import register

TOKENIZER_FILE = "tokenizer.json"
META_FILE = "neurosonic_tokenizer.json"


@dataclass
class TokenizerSpec:
    kind: str = "remi"                                   # remi | tsd
    beat_res: dict[str, int] = field(default_factory=lambda: {"0_4": 16, "4_12": 4})
    num_velocities: int = 32
    pitch_range: tuple[int, int] = (21, 109)
    sustain_to_duration: bool = True
    merge_tracks: bool = True

    def beat_res_tuple(self) -> dict[tuple[int, int], int]:
        return {tuple(int(x) for x in k.split("_")): v for k, v in self.beat_res.items()}

    def to_dict(self) -> dict:
        d = asdict(self)
        d["pitch_range"] = list(self.pitch_range)
        return d


def apply_sustain(score: symusic.Score) -> symusic.Score:
    """Extend note offsets through sustain-pedal regions (per track), then drop pedals.

    Works in ticks on a copy. Rule (as in Magenta's MAESTRO pipeline): while the pedal is down,
    a released note sustains until pedal-up, or until the same pitch is struck again."""
    s = score.copy()
    for tr in s.tracks:
        pedals = sorted((int(p.time), int(p.time + p.duration)) for p in tr.pedals)
        if not pedals or not len(tr.notes):
            tr.pedals.clear()
            continue
        notes = sorted(tr.notes, key=lambda n: (n.time, n.pitch))
        # next onset of the same pitch, to cut sustained notes at re-strikes
        next_same: dict[int, int] = {}
        nxt = [0] * len(notes)
        for i in range(len(notes) - 1, -1, -1):
            p = notes[i].pitch
            nxt[i] = next_same.get(p, 1 << 62)
            next_same[p] = notes[i].time
        starts = [p[0] for p in pedals]
        for i, n in enumerate(notes):
            off = n.time + n.duration
            # note-offs are not monotonic (notes are sorted by onset), so search per note:
            # the last pedal that went down at or before the note-off
            k = bisect.bisect_right(starts, off) - 1
            if k >= 0 and off <= pedals[k][1]:
                new_off = min(pedals[k][1], nxt[i])
                if new_off > off:
                    n.duration = new_off - n.time
        tr.notes.clear()
        tr.notes.extend(notes)
        tr.pedals.clear()
    return s


def _merge(score: symusic.Score) -> symusic.Score:
    out = symusic.Score(score.ticks_per_quarter)
    out.tempos.extend(score.tempos)
    out.time_signatures.extend(score.time_signatures)
    tr = symusic.Track(program=0, is_drum=False, name="piano")
    for t in score.tracks:
        if not t.is_drum:
            tr.notes.extend(t.notes)
    tr.notes.sort(key=lambda n: (n.time, n.pitch))
    out.tracks.append(tr)
    return out


class MiditokTokenizer:
    def __init__(self, spec: TokenizerSpec, tok: miditok.MusicTokenizer | None = None):
        self.spec = spec
        if tok is None:
            cfg = miditok.TokenizerConfig(
                pitch_range=tuple(spec.pitch_range),
                beat_res=spec.beat_res_tuple(),
                num_velocities=spec.num_velocities,
                special_tokens=["PAD", "BOS", "EOS"],
                use_tempos=False, use_time_signatures=False, use_sustain_pedals=False,
                use_programs=False, use_chords=False, use_rests=False,
            )
            cls = {"remi": miditok.REMI, "tsd": miditok.TSD}[spec.kind]
            tok = cls(cfg)
        self.tok = tok
        self.vocab_size = len(tok)
        self.pad_id = tok["PAD_None"]
        self.bos_id = tok["BOS_None"]
        self.eos_id = tok["EOS_None"]

    # ------------------------------------------------------------------ preprocessing
    def preprocess(self, score: symusic.Score) -> symusic.Score:
        if self.spec.sustain_to_duration:
            score = apply_sustain(score)
        if self.spec.merge_tracks:
            score = _merge(score)
        return score

    # ------------------------------------------------------------------ encode / decode
    def encode_score(self, score: symusic.Score, add_special: bool = True) -> list[int]:
        seqs = self.tok.encode(self.preprocess(score))
        seq = seqs[0] if isinstance(seqs, list) else seqs
        ids = list(seq.ids)
        return [self.bos_id, *ids, self.eos_id] if add_special else ids

    def encode_file(self, path: str | Path) -> list[int]:
        return self.encode_score(symusic.Score(str(path)))

    def decode_score(self, ids: list[int]) -> symusic.Score:
        special = {self.pad_id, self.bos_id, self.eos_id}
        body = [i for i in ids if i not in special and 0 <= i < self.vocab_size]
        score = self.tok.decode([body])
        return score

    def decode_to_file(self, tokens: list[int], path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.decode_score(tokens).dump_midi(str(path))

    def token_errors(self, ids: list[int]) -> float:
        """Fraction of grammatically invalid tokens (miditok's own check)."""
        special = {self.pad_id, self.bos_id, self.eos_id}
        body = [i for i in ids if i not in special]
        if not body:
            return 0.0
        seq = miditok.TokSequence(ids=body)
        self.tok.decode_token_ids(seq)
        self.tok.complete_sequence(seq)
        return float(self.tok.tokens_errors(seq))

    def config(self) -> dict:
        return {"type": self.spec.kind, "library": "miditok", "vocab_size": self.vocab_size,
                **self.spec.to_dict()}

    # ------------------------------------------------------------------ persistence
    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self.tok.save(d / TOKENIZER_FILE)
        (d / META_FILE).write_text(json.dumps(self.spec.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> "MiditokTokenizer":
        d = Path(directory)
        spec_d = json.loads((d / META_FILE).read_text(encoding="utf-8"))
        spec_d["pitch_range"] = tuple(spec_d["pitch_range"])
        spec = TokenizerSpec(**spec_d)
        cls_ = {"remi": miditok.REMI, "tsd": miditok.TSD}[spec.kind]
        return cls(spec, cls_(params=d / TOKENIZER_FILE))


@register("remi")
def _load_remi(cache_dir: Path) -> MiditokTokenizer:
    return MiditokTokenizer.load(cache_dir)


@register("tsd")
def _load_tsd(cache_dir: Path) -> MiditokTokenizer:
    return MiditokTokenizer.load(cache_dir)
