"""miditok-backed tokenizers (REMI, TSD) behind the MusicTokenizer interface.

Pre-processing applied before encoding (and recorded in the tokenizer config):

* sustain pedal folded into note durations (a note released while the pedal is down keeps
  sounding until the pedal lifts or the same pitch is re-struck), then pedal events dropped;
* drum tracks dropped; all remaining notes merged into one piano track.

MAESTRO note: every file carries placeholder 120 qpm / 4/4 metadata (they are performance
captures), so the beat grid is a fixed absolute-time grid: 1 beat = 0.5 s, 1 "bar" = 2 s.
Tempo and time-signature tokens are therefore disabled in the piano-only spec.

Multi-instrument spec (``use_programs=True``): tracks are kept, drums included, and every note
carries a Program token in one token stream; tempo and time-signature tokens can be enabled for
datasets where they are real (Lakh).

Conditioning (``control_tokens``): names such as ``style:lakh`` or ``inst:guitar`` get ids after
miditok's vocabulary. ``encode_with_prefix`` writes ``[BOS, *controls, cond:end, *music, EOS]``;
decoding drops control ids. They are plain vocabulary entries for the model.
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
    # multi-instrument / conditioning; the defaults reproduce the piano-only tokenizer
    use_programs: bool = False
    use_tempos: bool = False
    use_time_signatures: bool = False
    num_tempos: int = 32
    tempo_range: tuple[int, int] = (40, 250)
    control_tokens: list[str] = field(default_factory=list)

    def beat_res_tuple(self) -> dict[tuple[int, int], int]:
        return {tuple(int(x) for x in k.split("_")): v for k, v in self.beat_res.items()}

    def to_dict(self) -> dict:
        """Fields at their default are left out, so caches built before they existed keep their
        cache id (the id hashes this dict)."""
        d = asdict(self)
        d["pitch_range"] = list(self.pitch_range)
        d["tempo_range"] = list(self.tempo_range)
        defaults = TokenizerSpec()
        for k in ("use_programs", "use_tempos", "use_time_signatures", "num_tempos", "tempo_range",
                  "control_tokens"):
            if getattr(self, k) == getattr(defaults, k):
                d.pop(k)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> TokenizerSpec:
        d = dict(d)
        d["pitch_range"] = tuple(d["pitch_range"])
        if "tempo_range" in d:
            d["tempo_range"] = tuple(d["tempo_range"])
        return cls(**d)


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


COND_END = "cond:end"


class MiditokTokenizer:
    def __init__(self, spec: TokenizerSpec, tok: miditok.MusicTokenizer | None = None):
        if spec.use_programs and spec.merge_tracks:
            raise ValueError("use_programs keeps tracks: set merge_tracks=False")
        if spec.control_tokens and COND_END not in spec.control_tokens:
            raise ValueError(f"control_tokens must include {COND_END!r}")
        if len(set(spec.control_tokens)) != len(spec.control_tokens):
            raise ValueError("duplicate control tokens")
        self.spec = spec
        if tok is None:
            extra = {}
            if spec.use_programs:
                extra = {"one_token_stream_for_programs": True, "programs": list(range(-1, 128))}
            cfg = miditok.TokenizerConfig(
                pitch_range=tuple(spec.pitch_range),
                beat_res=spec.beat_res_tuple(),
                num_velocities=spec.num_velocities,
                special_tokens=["PAD", "BOS", "EOS"],
                use_tempos=spec.use_tempos, use_time_signatures=spec.use_time_signatures,
                num_tempos=spec.num_tempos, tempo_range=tuple(spec.tempo_range),
                use_sustain_pedals=False, use_programs=spec.use_programs,
                use_chords=False, use_rests=False, **extra,
            )
            cls = {"remi": miditok.REMI, "tsd": miditok.TSD}[spec.kind]
            tok = cls(cfg)
        self.tok = tok
        self.base_vocab_size = len(tok)
        self.control_ids = {name: self.base_vocab_size + i for i, name in enumerate(spec.control_tokens)}
        self.vocab_size = self.base_vocab_size + len(spec.control_tokens)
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

    def prefix_ids(self, controls: list[str]) -> list[int]:
        """[BOS, *controls, cond:end]. Unknown names raise, so a typo never trains silently."""
        unknown = [c for c in controls if c not in self.control_ids]
        if unknown:
            raise KeyError(f"unknown control tokens {unknown}")
        return [self.bos_id, *(self.control_ids[c] for c in controls), self.control_ids[COND_END]]

    def encode_with_prefix(self, score: symusic.Score, controls: list[str]) -> tuple[list[int], int]:
        """Token ids and the prefix length (BOS + controls + cond:end)."""
        prefix = self.prefix_ids(controls)
        return [*prefix, *self.encode_score(score, add_special=False), self.eos_id], len(prefix)

    def decode_score(self, ids: list[int]) -> symusic.Score:
        special = {self.pad_id, self.bos_id, self.eos_id}
        body = [i for i in ids if i not in special and 0 <= i < self.base_vocab_size]
        # one token stream for all programs: a flat sequence; otherwise one sequence per track
        return self.tok.decode(body if self.spec.use_programs else [body])

    def pitch_table(self) -> tuple[list[int], dict[int, int]]:
        """(pitch of each token id or -1, pitch -> token id) for pitched notes only.

        Drum notes use separate PitchDrum tokens (miditok default), so a table-driven transposition
        never moves drums."""
        of_id = [-1] * self.vocab_size
        to_id: dict[int, int] = {}
        for name, i in self.tok.vocab.items():
            if name.startswith("Pitch_"):
                p = int(name.split("_", 1)[1])
                of_id[i], to_id[p] = p, i
        return of_id, to_id

    def decode_to_file(self, tokens: list[int], path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.decode_score(tokens).dump_midi(str(path))

    def token_errors(self, ids: list[int]) -> float:
        """Fraction of grammatically invalid tokens (miditok's own check)."""
        special = {self.pad_id, self.bos_id, self.eos_id}
        body = [i for i in ids if i not in special and i < self.base_vocab_size]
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
    def load(cls, directory: str | Path) -> MiditokTokenizer:
        d = Path(directory)
        spec = TokenizerSpec.from_dict(json.loads((d / META_FILE).read_text(encoding="utf-8")))
        cls_ = {"remi": miditok.REMI, "tsd": miditok.TSD}[spec.kind]
        return cls(spec, cls_(params=d / TOKENIZER_FILE))


@register("remi")
def _load_remi(cache_dir: Path) -> MiditokTokenizer:
    return MiditokTokenizer.load(cache_dir)


@register("tsd")
def _load_tsd(cache_dir: Path) -> MiditokTokenizer:
    return MiditokTokenizer.load(cache_dir)
