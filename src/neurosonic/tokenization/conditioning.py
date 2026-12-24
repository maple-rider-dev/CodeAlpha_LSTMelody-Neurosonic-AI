"""Conditioning vocabulary shared by preprocessing, evaluation and the API (M7).

A conditioned sequence starts [BOS, <controls...>, cond:end, music...]. Controls in use:

* ``style:<source>``: which dataset a piece comes from (``maestro``, ``lakh``)
* ``composer:<surname>``: MAESTRO composers (``composer:other`` for the rest)
* ``inst:<family>``: General MIDI instrument families with notes in the piece, plus ``inst:drums``
"""

from __future__ import annotations

FAMILIES = ["piano", "chromatic", "organ", "guitar", "bass", "strings", "ensemble", "brass",
            "reed", "pipe", "synth_lead", "synth_pad", "synth_fx", "ethnic", "percussive", "sfx"]
DRUMS = "inst:drums"


def instrument_controls(score) -> list[str]:
    """inst:* controls for the tracks of a symusic Score that have notes (GM family = program // 8)."""
    fams = sorted({t.program // 8 for t in score.tracks if len(t.notes) and not t.is_drum})
    out = [f"inst:{FAMILIES[f]}" for f in fams]
    if any(len(t.notes) and t.is_drum for t in score.tracks):
        out.append(DRUMS)
    return out


def controls_in(tok, ids) -> list[str]:
    """Names of the control tokens among ids (in order)."""
    names = {v: k for k, v in tok.control_ids.items()}
    return [names[int(i)] for i in ids if int(i) in names]


def group(controls: list[str]) -> dict[str, list[str]]:
    """{"style": [...], "composer": [...], "inst": [...]} from control names (cond:end dropped)."""
    out: dict[str, list[str]] = {}
    for c in controls:
        kind, _, value = c.partition(":")
        if kind != "cond":
            out.setdefault(kind, []).append(value)
    return out


def set_scores(requested: list[set], produced: list[set]) -> dict:
    """Micro precision / recall / F1 and exact-match rate of produced vs requested label sets."""
    tp = sum(len(r & p) for r, p in zip(requested, produced, strict=True))
    n_req = sum(map(len, requested))
    n_prod = sum(map(len, produced))
    prec = tp / n_prod if n_prod else 0.0
    rec = tp / n_req if n_req else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    exact = sum(r == p for r, p in zip(requested, produced, strict=True)) / max(len(requested), 1)
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
            "exact_match": round(exact, 4), "n": len(requested)}


def options(tok) -> dict[str, list[str]] | None:
    """Control values a tokenizer accepts, grouped ({"style": [...], "composer": [...], "inst": [...]}),
    or None for an unconditioned tokenizer."""
    names = sorted(getattr(tok, "control_ids", {}), key=lambda c: tok.control_ids[c])
    return group(names) or None


def build_controls(tok, style: str | None = None, composer: str | None = None,
                   instruments: list[str] | None = None, upload_score=None) -> list[str]:
    """Validated control names in training order (style, composer, families, drums).

    * an unconditioned tokenizer accepts no controls (returns [])
    * style is required; composer only with style "maestro" (default "other" when available)
    * instruments default to the families of the uploaded MIDI; without an upload at least one
      is required, because every training piece had at least one inst:* control
    Raises ValueError with a user-facing message."""
    opts = options(tok)
    if opts is None:
        if style or composer or instruments:
            raise ValueError("this model has no conditioning controls (style/composer/instruments)")
        return []
    if not style:
        raise ValueError(f"this model needs a style: one of {opts.get('style', [])}")
    if style not in opts.get("style", []):
        raise ValueError(f"unknown style {style!r}; choose from {opts.get('style', [])}")
    names = [f"style:{style}"]
    composers = opts.get("composer", [])
    if style == "maestro" and composers:
        c = composer or ("other" if "other" in composers else None)
        if c not in composers:
            raise ValueError(f"unknown composer {composer!r}; choose from {composers}")
        names.append(f"composer:{c}")
    elif composer:
        raise ValueError("composer is only available with style 'maestro'")
    if instruments is None and upload_score is not None:
        inst = [c for c in instrument_controls(upload_score) if c in tok.control_ids]
    else:
        unknown = [i for i in instruments or [] if i not in opts.get("inst", [])]
        if unknown:
            raise ValueError(f"unknown instruments {unknown}; choose from {opts.get('inst', [])}")
        inst = [f"inst:{i}" for i in dict.fromkeys(instruments or [])]
    if not inst:
        raise ValueError("choose at least one instrument")
    return names + sorted(inst, key=lambda c: tok.control_ids[c])
