import { X } from "lucide-react";
import { NavLink } from "react-router-dom";
import { NAV_ITEMS } from "../../theme/tokens";

interface MobileMenuProps {
  open: boolean;
  onClose: () => void;
}

export function MobileMenu({ open, onClose }: MobileMenuProps) {
  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 lg:hidden"
      role="dialog"
      aria-modal="true"
      aria-label="Mobile navigation"
    >
      <button
        type="button"
        aria-label="Close navigation menu"
        className="fixed inset-0 bg-forest-deep/50 backdrop-blur-sm"
        onClick={onClose}
      />
      <nav className="relative z-10 flex h-full w-80 max-w-[85vw] flex-col bg-forest p-6 text-ivory shadow-2xl">
        <div className="flex items-center justify-between border-b border-white/15 pb-5">
          <div>
            <p className="font-serif text-xl font-semibold tracking-wider text-white">ARANYA</p>
            <p className="text-xs text-sage/80">Ecological Truth Platform</p>
          </div>
          <button
            type="button"
            aria-label="Close menu"
            onClick={onClose}
            className="flex h-10 w-10 items-center justify-center rounded-full text-ivory hover:bg-white/10"
          >
            <X className="h-5 w-5" aria-hidden="true" />
          </button>
        </div>
        <ul className="mt-6 flex flex-1 flex-col gap-1.5">
          {NAV_ITEMS.map((item) => (
            <li key={item.path}>
              <NavLink
                to={item.path}
                end={item.path === "/"}
                onClick={onClose}
                className={({ isActive }) =>
                  `block rounded-xl px-4 py-3 text-sm font-medium transition-colors ${
                    isActive
                      ? "bg-white/15 text-amber"
                      : "text-ivory/90 hover:bg-white/10 hover:text-white"
                  }`
                }
              >
                <span className="block">{item.label}</span>
                <span className="mt-0.5 block text-xs font-normal text-sage/75">
                  {item.description}
                </span>
              </NavLink>
            </li>
          ))}
        </ul>
        <div className="border-t border-white/15 pt-4 text-xs text-sage/80">
          Offline-compatible local platform · Zero remote APIs
        </div>
      </nav>
    </div>
  );
}
