/** ARANYA Mission 12 — Canonical design tokens & navigation metadata. */

export const COLORS = {
  forest: "#173D31",
  forestDeep: "#0F2921",
  moss: "#315C46",
  sage: "#E8EFE4",
  sageBorder: "#CFD9CB",
  ivory: "#F7F5EF",
  amber: "#D3A34A",
  amberSoft: "#FBF3E1",
  ink: "#18241E",
  inkMuted: "#4C5E54",
  rust: "#A24535",
  rustSoft: "#FBECE9",
  white: "#FFFFFF",
} as const;

export const REGION_COLORS = {
  CENTRAL: "#3D6E70",
  NORTH: "#173D31",
  SOUTH: "#D3A34A",
} as const;

export interface NavItem {
  label: string;
  path: string;
  shortLabel: string;
  description: string;
}

export const NAV_ITEMS: readonly NavItem[] = [
  {
    label: "Home",
    shortLabel: "Home",
    path: "/",
    description: "The ecological discovery and central mission.",
  },
  {
    label: "The Big Picture",
    shortLabel: "Big Picture",
    path: "/big-picture",
    description: "Regional biodiversity and true vs naive trends.",
  },
  {
    label: "What Are We Missing?",
    shortLabel: "Missing?",
    path: "/missing",
    description: "Missed detections, blind spots, and monitoring sensitivity.",
  },
  {
    label: "Hidden Biodiversity",
    shortLabel: "Species",
    path: "/biodiversity",
    description: "Species-level exploration and the Ghost Ledger.",
  },
  {
    label: "Where Should We Investigate?",
    shortLabel: "Investigate",
    path: "/investigate",
    description: "Interactive 30-unit field-verification planning map.",
  },
  {
    label: "Scientific Evidence",
    shortLabel: "Evidence",
    path: "/evidence",
    description: "Methods, uncertainty, claim boundaries, and audit trail.",
  },
] as const;
