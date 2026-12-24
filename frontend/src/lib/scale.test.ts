import { describe, expect, it } from "vitest";
import { extent, linear, nearestIndex, niceTicks } from "./scale";
import { fmtCompact, fmtTime, isBlackKey, pitchName } from "./format";

describe("scale", () => {
  it("maps and inverts", () => {
    const s = linear([0, 10], [100, 200]);
    expect(s(5)).toBe(150);
    expect(s.invert(175)).toBe(7.5);
  });
  it("nice ticks are round and cover the range", () => {
    expect(niceTicks(0, 1, 5)).toEqual([0, 0.2, 0.4, 0.6, 0.8, 1]);
    expect(niceTicks(3.2, 9.7, 4)).toEqual([4, 6, 8]);
  });
  it("extent ignores non-finite values", () => {
    expect(extent([NaN, 2, 5, Infinity])).toEqual([2, 5]);
    expect(extent([])).toEqual([0, 1]);
  });
  it("nearest index", () => {
    expect(nearestIndex([0, 10, 20, 30], 14)).toBe(1);
    expect(nearestIndex([0, 10, 20, 30], 16)).toBe(2);
    expect(nearestIndex([], 1)).toBe(-1);
  });
});

describe("format", () => {
  it("pitch names", () => {
    expect(pitchName(60)).toBe("C4");
    expect(pitchName(21)).toBe("A0");
    expect(isBlackKey(61)).toBe(true);
    expect(isBlackKey(60)).toBe(false);
  });
  it("compact and time", () => {
    expect(fmtCompact(12_400_000)).toBe("12.4M");
    expect(fmtTime(75.25)).toBe("1:15.3");
  });
});
