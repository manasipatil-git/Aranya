import { Link } from "react-router-dom";
import { MISSION02_NAV } from "../theme/tokens";

export function Mission02Page({ path }: { path: string }) {
  const section = MISSION02_NAV.find((item) => item.path === path) ?? MISSION02_NAV[0]!;
  const isOverview = section.path === "/mission02";

  return (
    <div className="mx-auto max-w-7xl px-5 py-14 sm:px-8 sm:py-20">
      <p className="font-mono text-xs uppercase tracking-[0.16em] text-moss">ARANYA <span className="px-2 text-ink-muted">·</span> Mission 02</p>
      <div className="mt-7 max-w-4xl">
        <h1 className="text-5xl leading-[0.98] text-ink sm:text-6xl">{isOverview ? "Biodiversity, examined with care." : section.label}</h1>
        <p className="mt-5 max-w-2xl text-lg leading-relaxed text-ink-muted">{isOverview ? "Independent audio and image observations are reviewed through explicit evidence checks. An unusual embedding alone is never a discovery." : section.description}</p>
      </div>

      <section className="mt-12 max-w-3xl border-y border-sage-border py-6" aria-live="polite">
        <p className="font-mono text-xs uppercase tracking-[0.14em] text-moss">Data connection in progress</p>
        <p className="mt-3 leading-relaxed text-ink-muted">This view is being connected to the verified Mission 02 export. No values are shown until they can be traced to the source results.</p>
      </section>

      <nav aria-label="Mission 02 sections" className="mt-10 grid max-w-5xl gap-x-10 sm:grid-cols-2 lg:grid-cols-4">
        {MISSION02_NAV.map((item, index) => (
          <Link key={item.path} to={item.path} className="group flex items-center gap-4 border-b border-sage-border py-4 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-moss">
            <span className="font-mono text-xs text-ink-muted">{String(index + 1).padStart(2, "0")}</span>
            <span className="flex-1 text-sm text-ink group-hover:text-moss">{item.label}</span>
            <span aria-hidden="true" className="text-ink-muted transition-transform group-hover:translate-x-1">→</span>
          </Link>
        ))}
      </nav>
    </div>
  );
}
