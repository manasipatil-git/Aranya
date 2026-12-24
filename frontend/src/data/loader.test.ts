import { describe, expect, it } from "vitest";
import { assertNoForbiddenKeys } from "./loader";

describe("ARANYA frontend data safety guards", () => {
  it("allows clean scientific objects with preserved null values", () => {
    expect(() =>
      assertNoForbiddenKeys({
        partition: "BLIND_ESTIMATE_ONLY",
        true_occupancy_rate: null,
        p_present: 0.48,
        nested: [{ site_id: "SITE-001", ssi: 0.71 }],
      }),
    ).not.toThrow();
  });

  it("blocks forbidden occupancy and ground-truth keys at any nesting depth", () => {
    expect(() => assertNoForbiddenKeys({ occupied: 1 })).toThrow(/occupied/i);
    expect(() => assertNoForbiddenKeys({ nested: [{ ground_truth: true }] })).toThrow(
      /ground_truth/i,
    );
    expect(() => assertNoForbiddenKeys({ items: [{ blind_label: 0 }] })).toThrow(
      /blind_label/i,
    );
  });

  it("blocks fabricated GPS coordinate keys", () => {
    expect(() => assertNoForbiddenKeys({ lat: 11.4, lon: 76.7 })).toThrow(/lat/i);
    expect(() => assertNoForbiddenKeys({ latitude: 11.4 })).toThrow(/latitude/i);
    expect(() => assertNoForbiddenKeys({ longitude: 76.7 })).toThrow(/longitude/i);
  });
});
