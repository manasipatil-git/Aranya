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
  { label: "Bird Audio Check", shortLabel: "Bird Audio", path: "/audio", description: "Listen to samples or upload a bird recording." },
  { label: "Wildlife Photo Check", shortLabel: "Photos", path: "/photo", description: "Spot animals, people, or vehicles in camera-trap photos." },
  { label: "Overview & Archive", shortLabel: "Archive", path: "/mission02", description: "Saved Mission 02 findings and system status." },
  { label: "Falsification Engine", shortLabel: "Falsification", path: "/mission02/falsification", description: "Ordered evidence checks and verdicts." },
  { label: "Full Evidence Lab", shortLabel: "Lab", path: "/lab", description: "Advanced lab with batch discovery." },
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
