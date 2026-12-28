import { describe, expect, it } from 'vitest';
import { levelAt } from '../src/coverageStats';
import type { CoverageResult } from '../src/engine/CoverageEngine';
import { analyzeLink, linkColor } from '../src/engine/link';

describe('levelAt', () => {
  const result = {
    dbm: Float32Array.from([-80, -90, NaN, -110]),
    width: 2,
    height: 2,
    bounds: { north: 41, south: 40, west: -4, east: -3 },
    pixelDegrees: 0.5,
  } as CoverageResult;
  it('reads the cell under a point, row 0 being north', () => {
    expect(levelAt(result, 40.9, -3.9)).toBe(-80);
    expect(levelAt(result, 40.1, -3.1)).toBe(-110);
  });
  it('is null where nothing was computed', () => {
    expect(levelAt(result, 40.1, -3.9)).toBeNull();
    expect(levelAt(result, 42, -3.9)).toBeNull();
  });
});

describe('profile with buildings', () => {
  const input = { txHeightM: 5, rxHeightM: 5, frequencyMhz: 868, dbm: -100, rxGainDbi: 0, rxSensitivityDbm: -127 };
  const profile = [0, 0.5, 1].map((distanceKm, i) => ({ distanceKm, groundM: i === 1 ? 130 : 100, bareM: 100 }));
  it('is blocked by the building and still knows the ground below', () => {
    const a = analyzeLink({ ...input, profile });
    expect(a.losClear).toBe(false);
    expect(a.samples[1].curvedGroundM - a.samples[1].curvedBareM).toBeCloseTo(30);
    expect(linkColor(a)).toBe('#f5c518');
  });
  it('has no verdict without a level', () => {
    expect(linkColor(analyzeLink({ ...input, dbm: NaN, profile }))).toBe('#9aa0aa');
  });
});
