import { useEffect } from "react";
import { X } from "lucide-react";
import { NavLink } from "react-router-dom";
import { MISSION02_NAV, MISSION12_NAV, type NavItem } from "../../theme/tokens";

interface MobileMenuProps {
  open: boolean;
  onClose: () => void;
}

function MobileNavGroup({ label, items, onClose }: { label: string; items: readonly NavItem[]; onClose: () => void }) {
  return (
    <section className="mt-6 first:mt-5">
      <h2 className="mb-2 px-3 font-mono text-xs uppercase tracking-[0.14em] text-sage/70">{label}</h2>
      <ul className="space-y-0.5">
        {items.map((item) => (
          <li key={item.path}>
            <NavLink
              to={item.path}
              end={item.path === "/" || item.path === "/mission02"}
              onClick={onClose}
              className={({ isActive }) => `block border-l px-3 py-2.5 ${isActive ? "border-amber bg-white/10 text-white" : "border-transparent text-ivory/90 hover:bg-white/5"}`}
            >
              <span className="block text-sm">{item.label}</span>
              <span className="mt-0.5 block text-xs leading-relaxed text-sage/65">{item.description}</span>
            </NavLink>
          </li>
        ))}
      </ul>
    </section>
  );
}

export function MobileMenu({ open, onClose }: MobileMenuProps) {
  useEffect(() => {
    if (!open) return undefined;
    const onKeyDown = (event: KeyboardEvent) => { if (event.key === "Escape") onClose(); };
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div id="mobile-navigation" className="fixed inset-0 z-50 lg:hidden" role="dialog" aria-modal="true" aria-label="ARANYA navigation">
      <button type="button" aria-label="Close navigation menu" className="fixed inset-0 bg-forest-deep/55" onClick={onClose} />
      <nav className="relative z-10 flex h-full w-80 max-w-[88vw] flex-col overflow-y-auto bg-forest px-5 py-5 text-ivory shadow-2xl">
        <div className="flex items-center justify-between border-b border-white/15 pb-4">
          <div>
            <p className="font-serif text-2xl leading-none text-white">ARANYA</p>
            <p className="mt-1 font-mono text-xs tracking-wide text-sage/70">Research interface</p>
          </div>
          <button type="button" aria-label="Close menu" onClick={onClose} className="flex h-10 w-10 items-center justify-center rounded-sm text-ivory hover:bg-white/10 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-amber">
            <X className="h-5 w-5" aria-hidden="true" />
          </button>
        </div>
        <MobileNavGroup label="Mission 02" items={MISSION02_NAV} onClose={onClose} />
        <MobileNavGroup label="Mission 12 · synthetic data" items={MISSION12_NAV} onClose={onClose} />
        <p className="mt-8 border-t border-white/15 pt-4 font-mono text-xs leading-relaxed text-sage/65">Mission 02 results and Mission 12 synthetic results are shown separately.</p>
      </nav>
    </div>
  );
}
