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
  { label: "Audio intelligence", shortLabel: "Audio", path: "/mission02/audio", description: "Bird sound detections and reference comparisons." },
  { label: "Image intelligence", shortLabel: "Images", path: "/mission02/images", description: "Camera-trap detections and image embeddings." },
  { label: "Falsification engine", shortLabel: "Falsification", path: "/mission02/falsification", description: "Evidence checks and current verdicts." },
  { label: "Investigation queue", shortLabel: "Investigate", path: "/mission02/investigate", description: "Observations requiring expert review." },
  { label: "Reference banks", shortLabel: "Banks", path: "/mission02/banks", description: "Separate audio and image reference coverage." },
  { label: "Model evaluation", shortLabel: "Evaluation", path: "/mission02/evaluation", description: "Recognition and open-set evaluation results." },
  { label: "Limitations", shortLabel: "Limitations", path: "/mission02/limitations", description: "Dataset and model boundaries." },
] as const;

export const MISSION12_NAV: readonly NavItem[] = [
  { label: "Home", shortLabel: "Home", path: "/", description: "The synthetic Mission 12 discovery." },
  { label: "The Big Picture", shortLabel: "Big Picture", path: "/big-picture", description: "Regional biodiversity and true vs naive trends." },
  { label: "What Are We Missing?", shortLabel: "Missing?", path: "/missing", description: "Missed detections, blind spots, and monitoring sensitivity." },
  { label: "Hidden Biodiversity", shortLabel: "Species", path: "/biodiversity", description: "Species-level exploration and the Ghost Ledger." },
  { label: "Where Should We Investigate?", shortLabel: "Investigate", path: "/investigate", description: "Interactive 30-unit field-verification planning." },
  { label: "Scientific Evidence", shortLabel: "Evidence", path: "/evidence", description: "Methods, uncertainty, claim boundaries, and audit trail." },
] as const;

/** Kept for existing Mission 12 page consumers. */
export const NAV_ITEMS = MISSION12_NAV;
