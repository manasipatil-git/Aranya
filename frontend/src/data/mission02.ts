import type { Mission02QueueItem, Mission02Record, Mission02Summary } from "../types/mission02";

const cache = new Map<string, Promise<unknown>>();

async function loadJson<T>(name: string): Promise<T> {
  const cached = cache.get(name);
  if (cached) return cached as Promise<T>;
  const request = fetch(`/data/mission02/${name}`, { headers: { Accept: "application/json" } })
    .then(async (response) => {
      if (!response.ok) throw new Error(`Could not load Mission 02 data (HTTP ${response.status}).`);
      return (await response.json()) as T;
    })
    .catch((error: unknown) => {
      cache.delete(name);
      throw error;
    });
  cache.set(name, request);
  return request as Promise<T>;
}

export interface Mission02Payload {
  summary: Mission02Summary;
  records: Mission02Record[];
}

export function loadMission02Summary(): Promise<Mission02Summary> {
  return loadJson<Mission02Summary>("summary.json");
}

export async function loadMission02(): Promise<Mission02Payload> {
  const [summary, records] = await Promise.all([
    loadMission02Summary(),
    loadJson<Mission02Record[]>("records.json"),
  ]);
  if (summary.totalRecords !== records.length) {
    throw new Error("Mission 02 export integrity check failed: summary record count does not match the exported records.");
  }
  if (records.filter((record) => record.final_verdict === "candidate_biological_pattern").length !== summary.qualifyingCandidates) {
    throw new Error("Mission 02 export integrity check failed: candidate count does not match final verdicts.");
  }
  return { summary, records };
}

export function loadMission02Queue(): Promise<Mission02QueueItem[]> {
  return loadJson<Mission02QueueItem[]>("queue.json");
}
