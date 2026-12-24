/**
 * Pure, testable data transforms for Stage 4 discovery pages.
 * Strictly preserves `null` values (never coerces missing values to 0).
 */

import type {
  EcologicalStatus,
  GhostLedgerRecord,
  MonitoringSensitivityRow,
  PartitionKey,
  RegionCode,
  RegionalTrendRow,
  SpeciesData,
  SpeciesMetadata,
  SpeciesSsiRow,
  SsiData,
  WaveCode,
} from "../types/aranya";

export const WAVES: readonly WaveCode[] = ["W0", "W1", "W2", "W3"];
export const REGIONS: readonly RegionCode[] = ["CENTRAL", "NORTH", "SOUTH"];

export type RegionFilter = "ALL" | RegionCode;
export type DifficultyFilter = "ALL" | "HIGH" | "MODERATE" | "LOWER";

export function formatGuildLabel(guild: string): string {
  return guild
    .split("_")
    .filter(Boolean)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(" ");
}

export function formatRegionLabel(region: RegionCode): string {
  return region.charAt(0) + region.slice(1).toLowerCase();
}

export function formatPercent(val: number | null | undefined, digits = 1): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return "—";
  return `${(val * 100).toFixed(digits)}%`;
}

export function formatNumber(val: number | null | undefined, digits = 3): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return "—";
  return val.toFixed(digits);
}

export function difficultyTier(ssi: number | null | undefined): "HIGH" | "MODERATE" | "LOWER" | null {
  if (ssi === null || ssi === undefined || !Number.isFinite(ssi)) return null;
  if (ssi >= 0.55) return "HIGH";
  if (ssi >= 0.40) return "MODERATE";
  return "LOWER";
}

export function difficultyLabel(tier: "HIGH" | "MODERATE" | "LOWER" | null): string {
  if (tier === "HIGH") return "High challenge";
  if (tier === "MODERATE") return "Moderate challenge";
  if (tier === "LOWER") return "Lower challenge";
  return "Not available";
}

export interface TrendWavePoint {
  wave: WaveCode;
  CENTRAL_hmm: number | null;
  NORTH_hmm: number | null;
  SOUTH_hmm: number | null;
  CENTRAL_true: number | null;
  NORTH_true: number | null;
  SOUTH_true: number | null;
  CENTRAL_naive: number | null;
  NORTH_naive: number | null;
  SOUTH_naive: number | null;
}

/** Build wide 4-wave series preserving `null` for BLIND reference/naive fields. */
export function buildRegionalTrendSeries(
  rows: RegionalTrendRow[],
  partition: PartitionKey,
): TrendWavePoint[] {
  const showRef = partition === "CAL_OOF";
  return WAVES.map((w) => {
    const pick = (r: RegionCode) => rows.find((row) => row.region === r && row.wave === w) ?? null;
    const c = pick("CENTRAL");
    const n = pick("NORTH");
    const s = pick("SOUTH");
    return {
      wave: w,
      CENTRAL_hmm: c ? c.dynamic_fp_p_present : null,
      NORTH_hmm: n ? n.dynamic_fp_p_present : null,
      SOUTH_hmm: s ? s.dynamic_fp_p_present : null,
      CENTRAL_true: showRef && c ? c.true_occupancy_rate : null,
      NORTH_true: showRef && n ? n.true_occupancy_rate : null,
      SOUTH_true: showRef && s ? s.true_occupancy_rate : null,
      CENTRAL_naive: showRef && c ? c.any_report_baseline : null,
      NORTH_naive: showRef && n ? n.any_report_baseline : null,
      SOUTH_naive: showRef && s ? s.any_report_baseline : null,
    };
  });
}

export interface SsiWavePoint {
  wave: WaveCode;
  CENTRAL: number | null;
  NORTH: number | null;
  SOUTH: number | null;
}

export function buildSsiWaveSeries(rows: SsiData["by_region_wave"]): SsiWavePoint[] {
  return WAVES.map((w) => {
    const find = (r: RegionCode) => rows.find((row) => row.region === r && row.wave === w)?.mean_ssi ?? null;
    return {
      wave: w,
      CENTRAL: find("CENTRAL"),
      NORTH: find("NORTH"),
      SOUTH: find("SOUTH"),
    };
  });
}

export interface SensitivityWavePoint {
  wave: WaveCode;
  raw: number | null;
  frozenOcc: number | null;
  scenD: number | null;
  scenA: number | null;
  scenB: number | null;
  scenC: number | null;
  scenBExtrapolated: boolean;
}

export function buildSensitivitySeries(
  rows: MonitoringSensitivityRow[],
  region: RegionCode,
): SensitivityWavePoint[] {
  return WAVES.map((w) => {
    const sub = rows.filter((r) => r.region === region && r.wave === w);
    const byCode = (code: "A" | "B" | "C" | "D") => sub.find((r) => r.scenario_code === code) ?? null;
    const d = byCode("D");
    const a = byCode("A");
    const b = byCode("B");
    const c = byCode("C");
    return {
      wave: w,
      raw: d ? d.observed_raw_report_rate : null,
      frozenOcc: d ? d.frozen_stage4_occ_mean : null,
      scenD: d ? d.model_implied_det_rate : null,
      scenA: a ? a.model_implied_det_rate : null,
      scenB: b ? b.model_implied_det_rate : null,
      scenC: c ? c.model_implied_det_rate : null,
      scenBExtrapolated: b ? b.data_support_status !== "supported" : false,
    };
  });
}

export interface EnrichedSpecies {
  meta: SpeciesMetadata;
  ssi: SpeciesSsiRow | null;
  tier: "HIGH" | "MODERATE" | "LOWER" | null;
  challengeNote: string;
}

export function enrichSpeciesList(data: SpeciesData): EnrichedSpecies[] {
  return data.species_metadata.map((meta) => {
    const ssi = data.ssi_by_species.find((s) => s.species_id === meta.species_id) ?? null;
    const tier = difficultyTier(ssi?.mean_ssi ?? null);
    const bestSensor =
      meta.audio_suitability >= meta.camera_suitability ? "acoustic microphones" : "camera traps";
    const weakSensor =
      meta.audio_suitability >= meta.camera_suitability ? "camera traps" : "acoustic microphones";
    const challengeNote =
      tier === "HIGH"
        ? `Challenging to monitor reliably — better suited to ${bestSensor}, often missed by ${weakSensor}.`
        : tier === "MODERATE"
          ? `Moderately observable — ${bestSensor} outperform ${weakSensor} across typical site conditions.`
          : `Relatively observable with ${bestSensor}, though false alarms and quiet waves still require checking.`;
    return { meta, ssi, tier, challengeNote };
  });
}

export function filterSpecies(
  items: EnrichedSpecies[],
  guild: string,
  difficulty: DifficultyFilter,
): EnrichedSpecies[] {
  return items.filter((item) => {
    if (guild !== "ALL" && item.meta.guild !== guild) return false;
    if (difficulty !== "ALL" && item.tier !== difficulty) return false;
    return true;
  });
}

export function filterLedgerForSpecies(
  records: GhostLedgerRecord[],
  speciesId: string,
  statusFilter: "ALL" | EcologicalStatus = "ALL",
): GhostLedgerRecord[] {
  return records.filter(
    (r) => r.species_id === speciesId && (statusFilter === "ALL" || r.ecological_status === statusFilter),
  );
}
