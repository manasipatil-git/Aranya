import { mkdir, readFile, writeFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";

const frontendRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const repoRoot = resolve(frontendRoot, "..");
const sourceRoot = resolve(repoRoot, "outputs", "v3", "p6");
const stage2Root = resolve(sourceRoot, "stage2");
const outputRoot = resolve(frontendRoot, "public", "data", "mission02");

async function readJson(path) {
  return JSON.parse(await readFile(path, "utf8"));
}

function parseCsv(text) {
  const rows = [];
  let row = [];
  let field = "";
  let quoted = false;
  for (let i = 0; i < text.length; i += 1) {
    const char = text[i];
    if (quoted) {
      if (char === '"' && text[i + 1] === '"') { field += '"'; i += 1; }
      else if (char === '"') quoted = false;
      else field += char;
    } else if (char === '"') quoted = true;
    else if (char === ",") { row.push(field); field = ""; }
    else if (char === "\n") { row.push(field.replace(/\r$/, "")); rows.push(row); row = []; field = ""; }
    else field += char;
  }
  if (field.length || row.length) { row.push(field.replace(/\r$/, "")); rows.push(row); }
  const [headers, ...body] = rows;
  if (!headers?.length) throw new Error("CSV source has no header row.");
  return body.filter((values) => values.some((value) => value !== "")).map((values) =>
    Object.fromEntries(headers.map((header, index) => [header, values[index] ?? ""])),
  );
}

function counts(records, selector) {
  return records.reduce((result, record) => {
    const key = selector(record);
    result[key] = (result[key] ?? 0) + 1;
    return result;
  }, {});
}

const [phase6, audit, verdictCsv, queueCsv] = await Promise.all([
  readJson(resolve(stage2Root, "records.json")),
  readJson(resolve(sourceRoot, "final_audit", "final_audit_summary.json")),
  readFile(resolve(stage2Root, "verdicts.csv"), "utf8"),
  readFile(resolve(stage2Root, "candidate_queue.csv"), "utf8"),
]);

const records = phase6.records;
if (!Array.isArray(records)) throw new Error("Phase 6 records payload is missing its records array.");
const verdictRows = parseCsv(verdictCsv);
const queue = parseCsv(queueCsv);
if (records.length !== audit.total_stage2_records || records.length !== verdictRows.length || records.length !== queue.length) {
  throw new Error(`Record count mismatch: records=${records.length}, verdicts=${verdictRows.length}, queue=${queue.length}, audit=${audit.total_stage2_records}.`);
}

for (let index = 0; index < records.length; index += 1) {
  const record = records[index];
  const row = verdictRows[index];
  if (record.entity_id !== row.entity_id || record.final_verdict !== row.final_verdict || record.modality !== row.modality) {
    throw new Error(`Phase 6 record and verdict CSV disagree at row ${index + 2}.`);
  }
}

const observations = records.filter((record) => record.entity_type === "observation");
const clusters = records.filter((record) => record.entity_type === "cluster");
const audioObservations = observations.filter((record) => record.modality === "audio");
const imageObservations = observations.filter((record) => record.modality === "image");
const observedCounts = {
  audio: counts(audioObservations, (record) => record.final_verdict),
  image: counts(imageObservations, (record) => record.final_verdict),
  clusters: counts(clusters, (record) => record.final_verdict),
};
const expectedCounts = {
  audio: audit.verdict_counts_audio_obs,
  image: audit.verdict_counts_image_obs,
  clusters: audit.verdict_counts_clusters,
};
for (const scope of Object.keys(expectedCounts)) {
  const expected = expectedCounts[scope];
  const actual = observedCounts[scope];
  for (const verdict of new Set([...Object.keys(expected), ...Object.keys(actual)])) {
    if ((actual[verdict] ?? 0) !== (expected[verdict] ?? 0)) {
      throw new Error(`Phase 6 verdict mismatch for ${scope}/${verdict}: records=${actual[verdict] ?? 0}, audit=${expected[verdict] ?? 0}.`);
    }
  }
}

const candidateCount = records.filter((record) => record.final_verdict === "candidate_biological_pattern").length;
if (candidateCount !== 0 || audit.qualifying_candidates !== 0 || phase6.cross_modal_links_created !== 0 || audit.real_cross_modal_links !== 0) {
  throw new Error("Phase 6 safeguards disagree: expected zero qualifying candidates and zero cross-modal links.");
}

const summary = {
  phase: "Phase 6 · final Stage 2 verdicts",
  totalRecords: records.length,
  observations: { audio: audioObservations.length, image: imageObservations.length },
  clusters: clusters.length,
  verdictCounts: observedCounts,
  qualifyingCandidates: audit.qualifying_candidates,
  crossModalLinks: audit.real_cross_modal_links,
  queueCount: queue.length,
  queuePriorities: counts(queue, (item) => item.priority_label),
  audioQuality: counts(audioObservations, (record) => record.quality_status ?? "not_available"),
  imageQuality: counts(imageObservations, (record) => record.quality_status ?? "not_available"),
  audioGeography: "Western Ghats, India",
  imageGeography: "CCT20: California and the US Southwest",
  datasetLabelsUsedInDecisionLogic: phase6.dataset_labels_used_in_decision_logic,
  linksAreIndependent: true,
};

await mkdir(outputRoot, { recursive: true });
await Promise.all([
  writeFile(resolve(outputRoot, "summary.json"), `${JSON.stringify(summary, null, 2)}\n`),
  writeFile(resolve(outputRoot, "records.json"), `${JSON.stringify(records, null, 2)}\n`),
  writeFile(resolve(outputRoot, "queue.json"), `${JSON.stringify(queue, null, 2)}\n`),
]);
console.log(`Exported ${records.length} Phase 6 records; audio=${audioObservations.length}, image=${imageObservations.length}, clusters=${clusters.length}, qualifying candidates=${candidateCount}.`);
