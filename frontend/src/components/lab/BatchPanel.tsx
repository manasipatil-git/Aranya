import { useState } from "react";

type Group = { modality: string; files: string[]; sessions: number; stable: boolean; similarity: number; verdict: string; against: string[] };
type Report = { groups: Group[]; excluded: { filename: string; reason: string }[]; notes: string[] };
type Entry = { file: File; session: string };

/** Upload several recordings, declare their sessions, and look for repeated unfamiliar sounds. */
export function BatchPanel({ onDone }: { onDone: () => void }) {
  const [entries, setEntries] = useState<Entry[]>([]);
  const [progress, setProgress] = useState("");
  const [report, setReport] = useState<Report | null>(null);
  const [error, setError] = useState("");

  const run = async () => {
    setError(""); setReport(null);
    try {
      const items: { id: string; session: string }[] = [];
      for (const [index, entry] of entries.entries()) {
        setProgress(`Analysing ${index + 1} of ${entries.length}…`);
        const response = await fetch(`/api/analyze?filename=${encodeURIComponent(entry.file.name)}`, { method: "POST", headers: { "X-Aranya": "lab" }, body: entry.file });
        const body = await response.json();
        if (!response.ok) throw new Error(`${entry.file.name}: ${body.error}`);
        items.push({ id: body.id, session: entry.session });
      }
      setProgress("Grouping unfamiliar observations…");
      const response = await fetch("/api/cluster", { method: "POST", headers: { "X-Aranya": "lab" }, body: JSON.stringify({ items }) });
      const body = await response.json();
      if (!response.ok) throw new Error(body.error);
      setReport(body);
      onDone();
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : "Batch failed.");
    } finally {
      setProgress("");
    }
  };

  return (
    <section className="mt-6 border border-sage-border bg-white/50 p-5" aria-label="Batch pattern discovery">
      <h2 className="font-mono text-xs uppercase tracking-[0.12em] text-moss">Find repeated unfamiliar sounds (batch of 4 or more)</h2>
      <p className="mt-2 text-sm text-ink-muted">Give each file a session label, such as place and date. Two files from the same session count as one observation.</p>
      <input aria-label="Choose batch files" type="file" multiple accept=".wav,.flac,.ogg,.mp3,.jpg,.jpeg,.png" className="mt-3 text-sm"
        onChange={(e) => { setEntries(Array.from(e.target.files ?? [], (file) => ({ file, session: "" }))); setReport(null); setError(""); }} />
      {entries.length ? (
        <ul className="mt-3 space-y-2">
          {entries.map((entry, i) => (
            <li key={`${entry.file.name}-${i}`} className="flex flex-wrap items-center gap-3 text-sm">
              <span className="min-w-0 flex-1 truncate">{entry.file.name}</span>
              <input aria-label={`Session for ${entry.file.name}`} placeholder="session label" value={entry.session} className="border border-sage-border bg-white px-2 py-1 text-xs"
                onChange={(e) => setEntries(entries.map((x, j) => (j === i ? { ...x, session: e.target.value } : x)))} />
            </li>
          ))}
        </ul>
      ) : null}
      <button type="button" onClick={run} disabled={entries.length < 4 || !!progress} className="mt-4 rounded-full bg-forest px-6 py-2 text-sm font-semibold text-white disabled:opacity-40">
        {progress || "Analyse and group"}
      </button>
      {error ? <p role="alert" className="mt-3 text-sm text-rust">{error}</p> : null}
      {report ? (
        <div className="mt-4" aria-live="polite">
          {report.groups.map((g, i) => (
            <div key={i} className={`mt-3 border p-4 ${g.verdict === "candidate_biological_pattern" ? "border-amber/50 bg-amber-soft" : "border-sage-border"}`}>
              <p className="font-serif text-xl">Group {i + 1}: {g.verdict === "candidate_biological_pattern" ? "worth expert review" : "not enough evidence"}</p>
              <p className="mt-1 font-mono text-xs">{g.files.length} {g.modality} files · {g.sessions} declared sessions · {g.stable ? "stable" : "unstable"} · similarity {g.similarity}</p>
              <p className="mt-2 break-words text-sm">{g.files.join(", ")}</p>
              {g.against.map((a) => <p key={a} className="mt-1 text-sm text-rust">{a}</p>)}
              {g.verdict === "candidate_biological_pattern" ? <p className="mt-2 text-xs">Not a confirmed species. A group can mix more than one kind of animal: listen to every file.</p> : null}
            </div>
          ))}
          {report.excluded.map((x) => <p key={x.filename + x.reason} className="mt-2 text-xs text-ink-muted">Left out: {x.filename}: {x.reason}</p>)}
          {report.notes.map((n) => <p key={n} className="mt-2 border-l-2 border-amber pl-3 text-xs">{n}</p>)}
        </div>
      ) : null}
    </section>
  );
}
