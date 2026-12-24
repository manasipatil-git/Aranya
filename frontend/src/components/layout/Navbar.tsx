import { Menu, Trees } from "lucide-react";
import { useState } from "react";
import { Link, NavLink } from "react-router-dom";
import { NAV_ITEMS } from "../../theme/tokens";
import { MobileMenu } from "./MobileMenu";

export function Navbar() {
  const [menuOpen, setMenuOpen] = useState(false);

  return (
    <>
      <header className="sticky top-0 z-40 border-b border-sage-border/80 bg-ivory/95 backdrop-blur-md">
        <div className="mx-auto flex h-16 max-w-7xl items-center justify-between gap-4 px-4 sm:px-6 lg:px-8">
          <Link
            to="/"
            className="flex shrink-0 items-center gap-2.5 rounded-lg py-1 text-forest focus-visible:ring-2 focus-visible:ring-amber"
          >
            <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-forest text-ivory">
              <Trees className="h-5 w-5" aria-hidden="true" />
            </span>
            <div className="leading-none">
              <span className="block font-serif text-lg font-semibold tracking-[0.14em] text-forest">
                ARANYA
              </span>
              <span className="hidden text-[10px] font-medium uppercase tracking-[0.16em] text-moss sm:block">
                Mission 12
              </span>
            </div>
          </Link>

          <nav aria-label="Primary navigation" className="hidden items-center gap-1 lg:flex">
            {NAV_ITEMS.map((item) => (
              <NavLink
                key={item.path}
                to={item.path}
                end={item.path === "/"}
                className={({ isActive }) =>
                  `whitespace-nowrap rounded-full px-3.5 py-2 text-xs font-semibold tracking-wide transition-colors xl:text-sm ${
                    isActive
                      ? "bg-forest text-ivory"
                      : "text-ink-muted hover:bg-sage hover:text-forest"
                  }`
                }
              >
                {item.shortLabel}
              </NavLink>
            ))}
          </nav>

          <button
            type="button"
            aria-label="Open navigation menu"
            aria-expanded={menuOpen}
            onClick={() => setMenuOpen(true)}
            className="inline-flex h-10 w-10 items-center justify-center rounded-xl border border-sage-border bg-white text-forest hover:bg-sage lg:hidden"
          >
            <Menu className="h-5 w-5" aria-hidden="true" />
          </button>
        </div>
      </header>
      <MobileMenu open={menuOpen} onClose={() => setMenuOpen(false)} />
    </>
  );
}
