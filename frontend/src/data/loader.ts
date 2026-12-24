/**
 * ARANYA Mission 12 — Safe, Read-Only Local JSON Loader.
 *
 * Guarantees:
 *  - Reads strictly from local `/data/...` static assets (never remote URLs).
 *  - Rejects `reference_occupancy.csv` or any forbidden ground-truth key recursively.
 *  - Preserves JSON `null` values (never coerces missing data to 0).
 *  - Enforces explicit `CAL_OOF` vs `BLIND_ESTIMATE_ONLY` partition selection; never merges them.
 */

import type {
  EvidenceData,
  ExpeditionData,
  GhostLedgerData,
  ManifestData,
  PartitionKey,
  SpeciesData,
  SsiData,
  SummaryData,
  TrendsData,
} from "../types/aranya";

const FORBIDDEN_KEYS = new Set([
  "occupied",
  "ground_truth",
  "true_label",
  "blind_label",
  "hidden_label",
  "lat",
  "lon",
  "latitude",
  "longitude",
]);

function partitionFolder(partition: PartitionKey): "cal" | "blind" {
  if (partition === "CAL_OOF") return "cal";
  if (partition === "BLIND_ESTIMATE_ONLY") return "blind";
  throw new Error(`Invalid partition key: ${String(partition)}`);
}

export function assertNoForbiddenKeys(value: unknown, path = "$"): void {
  if (Array.isArray(value)) {
    for (let i = 0; i < value.length; i += 1) {
      assertNoForbiddenKeys(value[i], `${path}[${i}]`);
    }
    return;
  }
  if (value !== null && typeof value === "object") {
    for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
      if (FORBIDDEN_KEYS.has(k.trim().toLowerCase())) {
        throw new Error(`Forbidden key "${k}" blocked at ${path}`);
      }
      assertNoForbiddenKeys(v, `${path}.${k}`);
    }
  }
}

const jsonCache = new Map<string, Promise<unknown>>();

export function clearLoaderCache(): void {
  jsonCache.clear();
}

async function fetchLocalJson<T>(relativePath: string): Promise<T> {
  if (relativePath.includes("://") || relativePath.toLowerCase().includes("reference_occupancy")) {
    throw new Error(`Blocked unsafe data path: ${relativePath}`);
  }
  const cleanRel = relativePath.replace(/^\/+/, "");
  const cached = jsonCache.get(cleanRel);
  if (cached) {
    return cached as Promise<T>;
  }
  const promise = (async () => {
    const response = await fetch(`/data/${cleanRel}`, {
      headers: { Accept: "application/json" },
    });
    if (!response.ok) {
      throw new Error(`Failed to load /data/${cleanRel} (HTTP ${response.status})`);
    }
    const data: unknown = await response.json();
    if (data === null || typeof data !== "object") {
      throw new Error(`Invalid JSON payload at /data/${cleanRel}`);
    }
    assertNoForbiddenKeys(data, cleanRel);
    return data;
  })().catch((err: unknown) => {
    jsonCache.delete(cleanRel);
    throw err;
  });
  jsonCache.set(cleanRel, promise);
  return promise as Promise<T>;
}

export function loadManifest(): Promise<ManifestData> {
  return fetchLocalJson<ManifestData>("manifest.json");
}

export function loadSummary(): Promise<SummaryData> {
  return fetchLocalJson<SummaryData>("summary.json");
}

export function loadEvidence(): Promise<EvidenceData> {
  return fetchLocalJson<EvidenceData>("evidence.json");
}

export function loadTrends(partition: PartitionKey): Promise<TrendsData> {
  return fetchLocalJson<TrendsData>(`${partitionFolder(partition)}/trends.json`);
}

export function loadSpecies(partition: PartitionKey): Promise<SpeciesData> {
  return fetchLocalJson<SpeciesData>(`${partitionFolder(partition)}/species.json`);
}

export function loadLedger(partition: PartitionKey): Promise<GhostLedgerData> {
  return fetchLocalJson<GhostLedgerData>(`${partitionFolder(partition)}/ledger.json`);
}

export function loadSsi(partition: PartitionKey): Promise<SsiData> {
  return fetchLocalJson<SsiData>(`${partitionFolder(partition)}/ssi.json`);
}

export function loadExpedition(partition: PartitionKey): Promise<ExpeditionData> {
  return fetchLocalJson<ExpeditionData>(`${partitionFolder(partition)}/expedition.json`);
}

export interface FoundationPayload {
  manifest: ManifestData;
  summary: SummaryData;
}

/** Loads ONLY lightweight metadata for initial HomePage render (never loads 2,400-row ledgers). */
export async function loadFoundationData(): Promise<FoundationPayload> {
  const [manifest, summary] = await Promise.all([loadManifest(), loadSummary()]);
  if (manifest.reference_occupancy_accessed !== false || manifest.blind_labels_accessed !== false) {
    throw new Error("Safety check failed: manifest reports ground-truth access.");
  }
  if (manifest.partitions.disjoint_verified !== true) {
    throw new Error("Safety check failed: CAL/BLIND disjointness not verified.");
  }
  return { manifest, summary };
}
