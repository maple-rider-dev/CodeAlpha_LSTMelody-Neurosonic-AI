import { describe, expect, it } from "vitest";
import { DRUM_COLOR, OTHER_COLOR, TRACK_SLOTS, trackStyles } from "./tracks";

const t = (index: number, program: number, notes: number, is_drum = false) =>
  ({ index, name: "", program, is_drum, notes });

describe("trackStyles", () => {
  it("returns null for a single pitched track", () => {
    expect(trackStyles({ tracks: [t(0, 0, 500), t(1, 40, 0)] })).toBeNull();
  });

  it("ranks pitched tracks by note count, folds extras into Other, outlines drums", () => {
    const s = trackStyles({ tracks: [t(0, 33, 100), t(1, 0, 400), t(2, 0, 50), t(3, 48, 30), t(4, 0, 900, true)] })!;
    expect(s.byTrack.get(1)).toMatchObject({ color: TRACK_SLOTS[0], label: "Piano" });
    expect(s.byTrack.get(0)).toMatchObject({ color: TRACK_SLOTS[1], label: "Bass" });
    expect(s.byTrack.get(2)).toMatchObject({ color: TRACK_SLOTS[2], label: "Piano 2" });
    expect(s.byTrack.get(3)).toMatchObject({ color: OTHER_COLOR, label: "Ensemble" });
    expect(s.byTrack.get(4)).toMatchObject({ color: DRUM_COLOR, drum: true });
    expect(s.legend.map((e) => e.label)).toEqual(["Piano", "Bass", "Piano 2", "Other (1)", "Drums"]);
  });

  it("drums alone still get a legend", () => {
    expect(trackStyles({ tracks: [t(0, 0, 10, true)] })?.legend).toEqual([
      { label: "Drums", color: DRUM_COLOR, drum: true, notes: 10 }]);
  });
});
