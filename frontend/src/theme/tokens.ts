/** ARANYA shared visual tokens and navigation metadata. */

export const COLORS = {
  forest: "#26382A",
  forestDeep: "#1A1B17",
  moss: "#5C6B2F",
  sage: "#E5E5D8",
  sageBorder: "#D3D2C7",
  ivory: "#EFEFE6",
  amber: "#B98A42",
  amberSoft: "#F3EBDD",
  ink: "#111210",
  inkMuted: "#65665F",
  rust: "#A24535",
  rustSoft: "#FBECE9",
  white: "#FAFAF6",
} as const;

export const REGION_COLORS = {
  CENTRAL: "#5C6B2F",
  NORTH: "#26382A",
  SOUTH: "#B98A42",
} as const;

export interface NavItem {
  label: string;
  path: string;
  shortLabel: string;
  description: string;
}

export const MISSION02_NAV: readonly NavItem[] = [
  { label: "Overview", shortLabel: "Overview", path: "/mission02", description: "Current Mission 02 findings and system status." },
  { label: "Falsification engine", shortLabel: "Falsification", path: "/mission02/falsification", description: "Evidence checks and current verdicts." },
  { label: "Evidence Lab · live", shortLabel: "Lab", path: "/lab", description: "Analyse a new recording or photo on this computer." },
] as const;

export const MISSION12_NAV: readonly NavItem[] = [
  { label: "Home", shortLabel: "Home", path: "/", description: "The synthetic Mission 12 discovery." },
  { label: "The Big Picture", shortLabel: "Big Picture", path: "/big-picture", description: "Regional biodiversity and true vs naive trends." },
  { label: "What Are We Missing?", shortLabel: "Missing?", path: "/missing", description: "Missed detections, blind spots, and monitoring sensitivity." },
  { label: "Hidden Biodiversity", shortLabel: "Species", path: "/biodiversity", description: "Species-level exploration and the Ghost Ledger." },
  { label: "Where To Investigate", shortLabel: "Expedition", path: "/investigate", description: "The 30-unit field-verification plan." },
] as const;

/** Kept for existing Mission 12 page consumers. */
export const NAV_ITEMS = MISSION12_NAV;
