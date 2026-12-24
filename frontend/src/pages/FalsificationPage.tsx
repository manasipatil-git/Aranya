import { useEffect, useMemo, useState } from "react";
import { Search, ShieldCheck } from "lucide-react";
import { ErrorState } from "../components/ui/ErrorState";
import { LoadingState } from "../components/ui/LoadingState";
import { loadMission02, type Mission02Payload } from "../data/mission02";
import type { Mission02Record, Mission02Verdict } from "../types/mission02";

const VERDICT_LABELS: Record<Mission02Verdict, string> = {
  known_species: "Known species",
  noise_or_artefact: "Noise or false trigger",
  candidate_biological_pattern: "Worth expert review",
  ambiguous_insufficient_evidence: "Not enough evidence",
};
const CHECK_LABELS: Record<string, string> = {
  provenance_validation: "Source trace",
  observation_quality: "Observation quality",
  detection_status: "Detection status",
  reference_bank_matcher_reliability: "Reference comparison",
  geographic_plausibility: "Geographic context",
  evidence_linkage_status: "Evidence linkage",
};

function VerdictTag({ verdict }: { verdict: Mission02Verdict }) {
  const tone = verdict === "known_species" ? "border-moss/35 bg-moss/10 text-forest" : verdict === "noise_or_artefact" ? "border-rust/30 bg-rust-soft text-rust" : verdict === "candidate_biological_pattern" ? "border-amber/50 bg-amber-soft text-[#6D4C12]" : "border-sage-border bg-white/50 text-ink-muted";
  return <span className={`inline-flex rounded-full border px-2.5 py-1 text-xs ${tone}`}>{VERDICT_LABELS[verdict]}</span>;
}

function EvidenceRow({ record }: { record: Mission02Record }) {
  return (
    <details className="group border-b border-sage-border">
      <summary className="flex cursor-pointer list-none flex-wrap items-center gap-x-4 gap-y-2 px-1 py-4 hover:bg-white/50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-moss">
        <span aria-hidden="true" className="flex h-6 w-6 items-center justify-center rounded-full border border-sage-border font-mono text-xs text-moss transition-transform group-open:rotate-45">+</span>
        <span className="min-w-0 flex-1 truncate text-sm text-ink" title={record.entity_id}>{record.entity_type === "cluster" ? "Cluster" : "Observation"} <span className="text-ink-muted">·</span> {record.entity_id}</span>
        <span className="font-mono text-xs capitalize text-ink-muted">{record.modality}</span>
        <VerdictTag verdict={record.final_verdict} />
      </summary>
      <div className="pb-5 pl-11 pr-2">
        <div className="grid gap-5 border-l border-sage-border pl-4 sm:grid-cols-2">
          <div>
            <h3 className="font-mono text-xs uppercase tracking-[0.12em] text-moss">Checks applied</h3>
            <ol className="mt-3 space-y-3">
              {record.checks.map((check) => (
                <li key={check.check_order} className="flex gap-3">
                  <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full border border-sage-border font-mono text-xs text-moss">{check.check_order}</span>
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-sm"><span className="text-ink">{CHECK_LABELS[check.check_name] ?? "Evidence check"}</span><span className="rounded-full bg-sage/70 px-2 py-0.5 font-mono text-xs text-ink-muted">{check.status.replace(/_/g, " ")}</span>{check.review_flag ? <span className="font-mono text-xs text-[#6D4C12]">review flag</span> : null}</div>
                    <details className="mt-1 text-xs text-ink-muted">
                      <summary className="w-fit cursor-pointer underline decoration-sage-border underline-offset-2">Technical detail</summary>
                      <p className="mt-2 max-w-xl break-words leading-relaxed">{check.explanation}</p>
                      <p className="mt-1 font-mono text-xs">{check.check_name} · {check.flag}</p>
                    </details>
                  </div>
                </li>
              ))}
            </ol>
          </div>
          <div>
            <h3 className="font-mono text-xs uppercase tracking-[0.12em] text-moss">Record context</h3>
            <dl className="mt-3 space-y-2 text-sm">
              <div className="flex justify-between gap-4 border-b border-sage-border/70 py-2"><dt className="text-ink-muted">Reference bank</dt><dd className="text-right text-ink">{record.bank_status.replace(/_/g, " ")}</dd></div>
              <div className="flex justify-between gap-4 border-b border-sage-border/70 py-2"><dt className="text-ink-muted">Quality</dt><dd className="text-right text-ink">{record.quality_status.replace(/_/g, " ")} · {record.quality_tier.replace(/_/g, " ")}</dd></div>
              <div className="flex justify-between gap-4 border-b border-sage-border/70 py-2"><dt className="text-ink-muted">Region</dt><dd className="text-right text-ink">{record.fauna_region || "Not available"}</dd></div>
              <div className="flex justify-between gap-4 border-b border-sage-border/70 py-2"><dt className="text-ink-muted">Possible match</dt><dd className="max-w-[65%] text-right text-ink">{record.possible_match || "Not available"}</dd></div>
              <div className="flex justify-between gap-4 py-2"><dt className="text-ink-muted">Other dataset link</dt><dd className="text-right text-ink">None · independent data</dd></div>
            </dl>
            <details className="mt-4 border-t border-sage-border pt-3 text-xs text-ink-muted">
              <summary className="cursor-pointer font-mono uppercase tracking-wide">Technical record</summary>
              <dl className="mt-3 grid grid-cols-[auto_1fr] gap-x-3 gap-y-2 font-mono text-xs">
                <dt>Final code</dt><dd className="break-all">{record.final_verdict}</dd>
                <dt>Original code</dt><dd className="break-all">{record.original_verdict}</dd>
                <dt>Technical status</dt><dd className="break-all">{record.technical_status}</dd>
                <dt>Changed</dt><dd>{record.verdict_changed ? "yes" : "no"}</dd>
                <dt>Failed gates</dt><dd className="break-all">{record.failed_gates?.length ? record.failed_gates.join(", ") : "none recorded"}</dd>
              </dl>
            </details>
          </div>
        </div>
      </div>
    </details>
  );
}

export function FalsificationPage() {
  const [payload, setPayload] = useState<Mission02Payload | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [modality, setModality] = useState("all");
  const [verdict, setVerdict] = useState("all");
  const [query, setQuery] = useState("");
  const [limit, setLimit] = useState(50);
  const load = () => { setLoading(true); setError(null); loadMission02().then(setPayload).catch((reason: unknown) => setError(reason instanceof Error ? reason.message : "Mission 02 data could not be loaded.")).finally(() => setLoading(false)); };
  useEffect(() => { load(); }, []);

  const filtered = useMemo(() => (payload?.records ?? []).filter((record) =>
    (modality === "all" || record.modality === modality || (modality === "clusters" && record.entity_type === "cluster")) &&
    (verdict === "all" || record.final_verdict === verdict) && record.entity_id.toLowerCase().includes(query.trim().toLowerCase()),
  ), [payload, modality, verdict, query]);
  const summaryCounts = payload?.summary.verdictCounts;
  const totalCounts = Object.values(summaryCounts ?? {}).reduce<Record<string, number>>((total, scope) => {
    for (const [key, value] of Object.entries(scope)) total[key] = (total[key] ?? 0) + value;
    return total;
  }, {});

  return (
    <div className="mx-auto max-w-7xl px-5 py-10 sm:px-8 sm:py-16">
      <p className="font-mono text-xs uppercase tracking-[0.16em] text-moss">ARANYA <span className="px-2 text-ink-muted">·</span> Mission 02 <span className="px-2 text-ink-muted">·</span> Evidence review</p>
      <div className="mt-7 grid gap-8 lg:grid-cols-[1fr_0.72fr] lg:items-end">
        <div><p className="font-mono text-xs uppercase tracking-[0.15em] text-ink-muted">Falsification engine</p><h1 className="mt-4 max-w-3xl text-5xl leading-[0.95] text-ink sm:text-6xl">Challenge the<br /><span className="text-ink-muted">unusual first.</span></h1><p className="mt-5 max-w-2xl text-base leading-relaxed text-ink-muted sm:text-lg">Every result is reviewed against provenance, quality, detection status, reference reliability, geographic context, and dataset linkage. “Unknown to our bank” does not establish a new species.</p></div>
        <div className="border-l-2 border-moss bg-sage/60 px-5 py-5 sm:px-6"><div className="flex items-center gap-3"><ShieldCheck className="h-5 w-5 text-moss" aria-hidden="true" /><p className="font-mono text-xs uppercase tracking-[0.13em] text-moss">Current outcome</p></div><p className="mt-4 font-serif text-4xl leading-none text-ink">0 candidate patterns</p><p className="mt-3 text-sm leading-relaxed text-ink-muted">No new species have been discovered. An embedding outlier is not promoted without sufficient independent evidence.</p></div>
      </div>

      {loading ? <div className="mt-12"><LoadingState message="Loading final evidence records…" /></div> : error ? <div className="mt-12"><ErrorState message={error} onRetry={load} /></div> : payload ? (
        <>
          <section aria-label="Final verdict totals" className="mt-12 grid gap-x-8 border-y border-sage-border sm:grid-cols-2 lg:grid-cols-4">
            {(["known_species", "noise_or_artefact", "ambiguous_insufficient_evidence", "candidate_biological_pattern"] as Mission02Verdict[]).map((key) => <div key={key} className="py-5"><VerdictTag verdict={key} /><p className="mt-3 font-serif text-4xl leading-none text-ink">{totalCounts[key] ?? 0}</p><p className="mt-2 text-xs text-ink-muted">across audio, image and cluster records</p></div>)}
          </section>

          <section className="mt-12">
            <div className="flex flex-col gap-5 border-b border-sage-border pb-5 lg:flex-row lg:items-end lg:justify-between">
              <div><p className="font-mono text-xs uppercase tracking-[0.14em] text-moss">Evidence ledger</p><h2 className="mt-2 font-serif text-3xl text-ink">Inspect each verdict</h2><p className="mt-2 max-w-xl text-sm leading-relaxed text-ink-muted">Expand a record to see the ordered checks. Technical codes, source paths and full explanations stay inside disclosures.</p></div>
              <div className="grid gap-3 sm:grid-cols-[minmax(210px,1fr)_auto_auto] lg:min-w-[550px]">
                <label className="relative"><span className="sr-only">Search record identifier</span><Search className="absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-ink-muted" aria-hidden="true" /><input value={query} onChange={(event) => { setQuery(event.target.value); setLimit(50); }} placeholder="Search record ID" className="h-10 w-full border border-sage-border bg-white/60 pl-9 pr-3 text-sm text-ink placeholder:text-ink-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-moss" /></label>
                <label className="flex items-center gap-2 text-xs text-ink-muted"><span className="sr-only">Filter modality</span><select value={modality} onChange={(event) => { setModality(event.target.value); setLimit(50); }} className="h-10 border border-sage-border bg-white/60 px-3 text-sm text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-moss"><option value="all">All modalities</option><option value="audio">Audio</option><option value="image">Image</option><option value="clusters">Clusters</option></select></label>
                <label className="flex items-center gap-2 text-xs text-ink-muted"><span className="sr-only">Filter verdict</span><select value={verdict} onChange={(event) => { setVerdict(event.target.value); setLimit(50); }} className="h-10 border border-sage-border bg-white/60 px-3 text-sm text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-moss"><option value="all">All verdicts</option><option value="known_species">Known species</option><option value="noise_or_artefact">Noise or false trigger</option><option value="ambiguous_insufficient_evidence">Not enough evidence</option><option value="candidate_biological_pattern">Worth expert review</option></select></label>
              </div>
            </div>
            <p className="py-3 font-mono text-xs text-ink-muted">Showing {Math.min(limit, filtered.length)} of {filtered.length} matching records · {payload.summary.totalRecords} total</p>
            {filtered.length ? <div>{filtered.slice(0, limit).map((record) => <EvidenceRow key={record.entity_id} record={record} />)}</div> : <div className="border-y border-sage-border py-10 text-center"><p className="text-base text-ink">No records match these filters.</p><button type="button" onClick={() => { setQuery(""); setModality("all"); setVerdict("all"); }} className="mt-3 text-sm text-moss underline underline-offset-4">Clear filters</button></div>}
            {filtered.length > limit ? <button type="button" onClick={() => setLimit((value) => value + 50)} className="mt-6 border border-sage-border px-4 py-2 text-sm text-ink hover:bg-white focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-moss">Show 50 more records</button> : null}
          </section>
        </>
      ) : null}
    </div>
  );
}
