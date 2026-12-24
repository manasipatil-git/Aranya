import { Menu, Trees } from "lucide-react";
import { useState } from "react";
import { Link, NavLink } from "react-router-dom";
import { MISSION02_NAV, MISSION12_NAV, type NavItem } from "../../theme/tokens";
import { MobileMenu } from "./MobileMenu";

function NavigationGroup({ label, items }: { label: string; items: readonly NavItem[] }) {
  return (
    <details className="group relative">
      <summary className="flex cursor-pointer list-none items-center gap-2 rounded-sm px-2 py-2 font-mono text-xs uppercase tracking-[0.12em] text-ink after:ml-0.5 after:text-ink-muted after:content-['+'] hover:text-moss focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-moss">
        {label}
      </summary>
      <div className="absolute right-0 top-full z-50 mt-2 w-64 border border-sage-border bg-[#F7F7F1] p-2 shadow-lg" onClick={(event) => { if ((event.target as HTMLElement).closest("a")) (event.currentTarget.parentElement as HTMLDetailsElement).open = false; }}>
        {items.map((item) => (
          <NavLink
            key={item.path}
            to={item.path}
            end={item.path === "/" || item.path === "/mission02"}
            className={({ isActive }) => `block border-b border-sage-border/70 px-3 py-3 text-sm last:border-0 ${isActive ? "text-moss" : "text-ink hover:bg-sage/60"}`}
          >
            {item.label}
          </NavLink>
        ))}
      </div>
    </details>
  );
}

export function Navbar() {
  const [menuOpen, setMenuOpen] = useState(false);

  return (
    <>
      <header className="sticky top-0 z-40 border-b border-sage-border bg-ivory/95 backdrop-blur-sm">
        <div className="mx-auto flex h-[3.75rem] max-w-7xl items-center justify-between gap-4 px-5 sm:px-8">
          <Link to="/" aria-label="ARANYA home" className="flex shrink-0 items-center gap-2.5 rounded-sm text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-moss">
            <Trees className="h-[18px] w-[18px] text-moss" aria-hidden="true" />
            <span className="font-serif text-[23px] leading-none tracking-[-0.04em]">ARANYA</span>
          </Link>

          <nav aria-label="Primary navigation" className="hidden items-center gap-1 lg:flex">
            <NavLink
              to="/audio"
              className={({ isActive }) => `rounded-full px-3.5 py-1.5 text-xs font-semibold transition ${isActive ? "bg-forest text-white" : "text-forest hover:bg-sage"}`}
            >
              Bird Audio
            </NavLink>
            <NavLink
              to="/photo"
              className={({ isActive }) => `rounded-full px-3.5 py-1.5 text-xs font-semibold transition ${isActive ? "bg-forest text-white" : "text-forest hover:bg-sage"}`}
            >
              Photos
            </NavLink>
            <NavLink
              to="/big-picture"
              className={({ isActive }) => `mr-2 rounded-full border px-3.5 py-1.5 text-xs font-semibold transition ${isActive ? "border-amber bg-amber text-forest-deep" : "border-amber/50 bg-amber-soft/70 text-[#5B4112] hover:bg-amber-soft"}`}
            >
              Population · Synthetic
            </NavLink>
            <span className="mx-1 h-1 w-1 rounded-full bg-moss" aria-hidden="true" />
            <NavigationGroup label="Archive & Lab" items={MISSION02_NAV} />
            <span className="mx-1 h-1 w-1 rounded-full bg-ink-muted/55" aria-hidden="true" />
            <NavigationGroup label="Mission 12" items={MISSION12_NAV} />
          </nav>

          <button
            type="button"
            aria-label="Open navigation menu"
            aria-expanded={menuOpen}
            aria-controls="mobile-navigation"
            onClick={() => setMenuOpen(true)}
            className="inline-flex h-10 w-10 items-center justify-center rounded-sm text-ink hover:bg-sage focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-moss lg:hidden"
          >
            <Menu className="h-5 w-5" aria-hidden="true" />
          </button>
        </div>
      </header>
      <MobileMenu open={menuOpen} onClose={() => setMenuOpen(false)} />
    </>
  );
}
