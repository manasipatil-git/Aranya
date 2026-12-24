import { ShieldCheck, Trees } from "lucide-react";
import { Link, useLocation } from "react-router-dom";
import { MISSION02_NAV, MISSION12_NAV } from "../../theme/tokens";

type FooterMode = "live" | "mission02" | "mission12";

function resolveFooterMode(pathname: string): FooterMode {
  if (pathname === "/lab" || pathname === "/audio" || pathname === "/photo") return "live";
  if (pathname === "/mission02" || pathname.startsWith("/mission02/")) return "mission02";
  return "mission12";
}

export function Footer() {
  const mode = resolveFooterMode(useLocation().pathname);
  const navItems = mode === "mission12" ? MISSION12_NAV : MISSION02_NAV;
  const crossLink =
    mode === "mission12"
      ? { to: "/mission02", label: "Mission 02 · Beyond the Canopy" }
      : { to: "/", label: "Mission 12 · The Ghost Population (synthetic)" };

  return (
    <footer className="mt-20 border-t border-sage-border bg-forest text-ivory">
      <div className="mx-auto max-w-7xl px-4 py-12 sm:px-6 lg:px-8">
        <div className="grid gap-10 md:grid-cols-3">
          <div>
            <div className="flex items-center gap-2.5">
              <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-white/10 text-amber">
                <Trees className="h-5 w-5" aria-hidden="true" />
              </span>
              <span className="font-serif text-xl font-semibold tracking-[0.14em] text-white">
                ARANYA
              </span>
            </div>
            <p className="mt-4 max-w-xs text-sm leading-relaxed text-sage/85">
              Research interface for biodiversity observation, transparent evidence checks, and careful investigation.
            </p>
          </div>

          <div>
            <p className="text-xs font-semibold uppercase tracking-[0.16em] text-amber">
              Explore
            </p>
            <ul className="mt-4 grid grid-cols-1 gap-2 text-sm text-sage/90 sm:grid-cols-2 md:grid-cols-1">
              {navItems.map((item) => (
                <li key={item.path}>
                  <Link to={item.path} className="transition-colors hover:text-white hover:underline">
                    {item.label}
                  </Link>
                </li>
              ))}
              <li className="pt-2 border-t border-white/10">
                <Link to={crossLink.to} className="text-amber/90 transition-colors hover:text-white hover:underline">
                  Switch to {crossLink.label}
                </Link>
              </li>
            </ul>
          </div>

          <div>
            <p className="text-xs font-semibold uppercase tracking-[0.16em] text-amber">
              Scientific Safeguards
            </p>
            <div className="mt-4 flex items-start gap-2.5 rounded-xl border border-white/15 bg-white/5 p-4 text-xs leading-relaxed text-sage/90">
              <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-amber" aria-hidden="true" />
              {mode === "live" ? (
                <p>
                  <strong>Live local AI inference:</strong> Audio uses real BirdNET v2.4 inference
                  and photos use MegaDetector V6 detection on this computer. Image species
                  comparison requires BioCLIP 2 (deferred on low-RAM CPUs) and reports explicitly
                  when unavailable. Similarity scores are not calibrated probabilities, live results
                  stay in memory only, and candidate patterns or similarity clusters are not
                  confirmed species discoveries.
                </p>
              ) : mode === "mission02" ? (
                <p>
                  <strong>Precomputed Mission 02 evidence:</strong> Read-only Phase 6 conservative
                  falsification archive across independent BirdCLEF 2024 (Western Ghats) audio and
                  CCT20 (US California/Southwest) camera-trap images (BirdNET v2.4, MegaDetector
                  V6, and BioCLIP 2). Zero cross-modal links, zero qualifying new-species
                  candidates, and zero confirmed new-species claims.
                </p>
              ) : (
                <p>
                  <strong>Synthetic monitoring data (Mission 12):</strong> Offline-compatible
                  read-only platform. Zero hidden <strong>BLIND</strong> occupancy labels accessed.
                  Detector outputs carry{" "}
                  <code className="rounded bg-white/10 px-1 py-0.5">is_synthetic = true</code>.
                  Occupancy estimates do not represent abundance or confirmed extinction.
                </p>
              )}
            </div>
          </div>
        </div>

        <div className="mt-10 flex flex-col items-start justify-between gap-2 border-t border-white/15 pt-6 text-xs text-sage/75 sm:flex-row sm:items-center">
          <p>
            {mode === "live"
              ? "ARANYA · Mission 02: Evidence Lab · Live local inference"
              : mode === "mission02"
                ? "ARANYA · Mission 02: Beyond the Canopy · Precomputed Phase 6 archive"
                : "ARANYA · Mission 12: The Ghost Population · Synthetic monitoring data"}
          </p>
          <p>
            {mode === "live"
              ? "No external CDNs · No cloud APIs · Models run on this computer"
              : mode === "mission02"
                ? "No external CDNs · No cloud APIs · Local verified Phase 6 exports"
                : "No external CDNs · No cloud APIs · Local verified JSON exports"}
          </p>
        </div>
      </div>
    </footer>
  );
}
