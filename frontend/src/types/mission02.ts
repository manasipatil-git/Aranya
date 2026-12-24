export type Mission02Verdict =
  | "known_species"
  | "noise_or_artefact"
  | "candidate_biological_pattern"
  | "ambiguous_insufficient_evidence";

export interface Mission02Check {
  check_name: string;
  check_order: number;
  explanation: string;
  flag: string;
  recommended_verdict_cap: Mission02Verdict | null;
  review_flag: boolean;
  status: string;
}

export interface Mission02Record {
  entity_id: string;
  entity_type: "observation" | "cluster";
  modality: "audio" | "image";
  original_verdict: Mission02Verdict;
  final_verdict: Mission02Verdict;
  verdict_changed: boolean;
  checks: Mission02Check[];
  bank_status: string;
  change_reasons: string[];
  failed_gates?: string[];
  gates: Record<string, unknown>;
  possible_match: string | null;
  match_confirmation_status: string;
  quality_status: string;
  quality_tier: string;
  quality_flags: string;
  review_flags: string[];
  artefact_flags: string[];
  fauna_region: string;
  link_status: string;
  score_name: string;
  score_value: number | null;
  threshold_used: number | null;
  technical_status: string;
  is_synthetic: boolean;
}

export interface Mission02Summary {
  phase: string;
  totalRecords: number;
  observations: { audio: number; image: number };
  clusters: number;
  verdictCounts: Record<string, Record<string, number>>;
  qualifyingCandidates: number;
  crossModalLinks: number;
  queueCount: number;
  queuePriorities: Record<string, number>;
  audioQuality: Record<string, number>;
  imageQuality: Record<string, number>;
  audioGeography: string;
  imageGeography: string;
  datasetLabelsUsedInDecisionLogic: boolean;
  linksAreIndependent: boolean;
}

export interface Mission02QueueItem {
  priority_rank: string;
  priority_label: string;
  entity_id: string;
  entity_type: string;
  modality: string;
  final_verdict: Mission02Verdict;
  possible_match: string;
  primary_reason: string;
  review_flags: string;
  quality_status: string;
  failed_gates: string;
  recommended_next_action: string;
  link_status: string;
}
