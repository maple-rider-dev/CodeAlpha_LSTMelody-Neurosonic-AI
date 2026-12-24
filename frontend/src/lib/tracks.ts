import type { NotesPayload } from "../api/types";

/** General MIDI instrument families (program // 8). Same order as the backend's conditioning.FAMILIES. */
export const GM_FAMILIES = ["Piano", "Chromatic perc.", "Organ", "Guitar", "Bass", "Strings", "Ensemble", "Brass",
  "Reed", "Pipe", "Synth lead", "Synth pad", "Synth FX", "Ethnic", "Percussive", "SFX"];

/** Backend control value ("synth_lead") -> display name ("Synth lead"). */
export const FAMILY_LABEL: Record<string, string> = {
  piano: "Piano", chromatic: "Chromatic perc.", organ: "Organ", guitar: "Guitar", bass: "Bass",
  strings: "Strings", ensemble: "Ensemble", brass: "Brass", reed: "Reed", pipe: "Pipe",
  synth_lead: "Synth lead", synth_pad: "Synth pad", synth_fx: "Synth FX", ethnic: "Ethnic",
  percussive: "Percussive", sfx: "SFX", drums: "Drums",
};

/**
 * Categorical slots validated together (all pairs: notes overlap like a scatter) on the dark
 * surface #101017: CVD ΔE >= 12.8, normal-vision ΔE >= 19.4, contrast >= 3:1. Only three are safe
 * at once, so further pitched tracks fold into "Other". Drums are drawn as outlines, not a hue.
 */
export const TRACK_SLOTS = ["#338ced", "#e76624", "#00a888"];
export const OTHER_COLOR = "#9c9c9c";
export const DRUM_COLOR = "#c9c9d4";

export interface TrackStyle {
  color: string;
  label: string;
  drum: boolean;
  notes: number;
}

export interface LegendEntry { label: string; color: string; drum: boolean; notes: number }

/**
 * Per-track styles for a multi-track piece, or null for a single pitched track (drawn in the
 * roll's default colour, no legend). Pitched tracks are ranked by note count once per piece, so a
 * track keeps its colour for the whole view.
 */
export function trackStyles(payload: Pick<NotesPayload, "tracks">): { byTrack: Map<number, TrackStyle>; legend: LegendEntry[] } | null {
  const used = payload.tracks.filter((t) => t.notes > 0);
  const pitched = used.filter((t) => !t.is_drum).sort((a, b) => b.notes - a.notes || a.index - b.index);
  const drums = used.filter((t) => t.is_drum);
  if (pitched.length + drums.length <= 1 && !drums.length) return null;

  const byTrack = new Map<number, TrackStyle>();
  const seen = new Map<string, number>();
  const name = (base: string) => {
    const k = (seen.get(base) ?? 0) + 1;
    seen.set(base, k);
    return k > 1 ? `${base} ${k}` : base;
  };
  const legend: LegendEntry[] = [];
  let other = 0;
  pitched.forEach((t, i) => {
    const label = name(GM_FAMILIES[Math.floor(t.program / 8)] ?? "Track");
    if (i < TRACK_SLOTS.length) {
      byTrack.set(t.index, { color: TRACK_SLOTS[i], label, drum: false, notes: t.notes });
      legend.push({ label, color: TRACK_SLOTS[i], drum: false, notes: t.notes });
    } else {
      byTrack.set(t.index, { color: OTHER_COLOR, label, drum: false, notes: t.notes });
      other += t.notes;
    }
  });
  if (other) legend.push({ label: `Other (${pitched.length - TRACK_SLOTS.length})`, color: OTHER_COLOR, drum: false, notes: other });
  let drumNotes = 0;
  for (const t of drums) {
    byTrack.set(t.index, { color: DRUM_COLOR, label: "Drums", drum: true, notes: t.notes });
    drumNotes += t.notes;
  }
  if (drumNotes) legend.push({ label: "Drums", color: DRUM_COLOR, drum: true, notes: drumNotes });
  return { byTrack, legend };
}
