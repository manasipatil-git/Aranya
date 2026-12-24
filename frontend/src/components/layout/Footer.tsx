import { ShieldCheck, Trees } from "lucide-react";
import { Link, useLocation } from "react-router-dom";
import { NAV_ITEMS } from "../../theme/tokens";

export function Footer() {
  const { pathname } = useLocation();
  const live = pathname === "/lab";
  const m02Archive = pathname.startsWith("/mission02");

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
              {NAV_ITEMS.map((item) => (
                <li key={item.path}>
                  <Link to={item.path} className="transition-colors hover:text-white hover:underline">
                    {item.label}
                  </Link>
                </li>
              ))}
            </ul>
          </div>

          <div>
            <p className="text-xs font-semibold uppercase tracking-[0.16em] text-amber">
              Scientific Safeguards
            </p>
            <div className="mt-4 flex items-start gap-2.5 rounded-xl border border-white/15 bg-white/5 p-4 text-xs leading-relaxed text-sage/90">
              <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-amber" aria-hidden="true" />
              {live ? (
                <p>
                  Live AI Analysis: Audio uses real BirdNET v2.4 inference and photos use MegaDetector V6 detection (BioCLIP 2 deferred on low-RAM CPUs). Similarity scores are not calibrated probabilities, and candidate patterns are not confirmed species discoveries.
                </p>
              ) : m02Archive ? (
                <p>
                  Mission 02 precomputed archive: read-only Phase 6 verdicts across independent BirdCLEF 2024 (Western Ghats) audio and CCT20 (US California/Southwest) camera-trap images. Zero cross-modal links and zero confirmed new-species claims.
                </p>
              ) : (
                <p>
                  Offline-compatible read-only platform. Zero hidden <strong>BLIND</strong>{" "}
                  occupancy labels accessed. Detector outputs carry{" "}
                  <code className="rounded bg-white/10 px-1 py-0.5">is_synthetic = true</code>.
                  Occupancy estimates do not represent abundance or confirmed extinction.
                </p>
              )}
            </div>
          </div>
        </div>

        <div className="mt-10 flex flex-col items-start justify-between gap-2 border-t border-white/15 pt-6 text-xs text-sage/75 sm:flex-row sm:items-center">
          <p>{live ? "ARANYA · Mission 02: live analysis · Mission 12 pages are synthetic demonstrations" : m02Archive ? "ARANYA · Mission 02: Beyond the Canopy · Precomputed Phase 6 archive" : "ARANYA · Mission 12: The Ghost Population · Synthetic demonstration"}</p>
          <p>{live ? "No external CDNs · No cloud APIs · Models run on this computer" : "No external CDNs · No cloud APIs · Local verified JSON exports"}</p>
        </div>
      </div>
    </footer>
  );
}
