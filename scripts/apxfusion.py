"""Validate the evidence attached to one graph optimization candidate."""

from __future__ import annotations

from pathlib import Path

import apxeval


MIN_REPLACED_CALLS = {
    "shared_input_projections": 2,
    "producer_consumer": 2,
    "stateful_subgraph": 2,
    "computation_reuse": 1,
    "dead_computation": 1,
    "immutable_preparation": 1,
}

REVIEW_FAMILIES = {
    "fusion": {"shared_input_projections", "producer_consumer", "stateful_subgraph"},
    "reuse": {"computation_reuse"},
    "dead_computation": {"dead_computation"},
    "immutable_preparation": {"immutable_preparation"},
}


def review(path, baseline, trace_sha256, attempts):
    """Validate the graph inventory against the current baseline and its evaluations."""
    document = apxeval.read(path)
    if type(document["schema_version"]) is not int or document["schema_version"] != 1:
        raise ValueError("unsupported graph review schema version")
    if (document["baseline_revision"] != baseline["revision"]
            or document["baseline_sha256"] != baseline["sha256"]
            or document["trace_sha256"] != trace_sha256):
        raise ValueError("graph review must cite the current baseline and trace")
    families = document["families"]
    if not isinstance(families, dict) or families.keys() != REVIEW_FAMILIES.keys():
        raise ValueError("graph review must cover fusion, reuse, dead computation and immutable preparation")
    used_decisions = set()
    for family, patterns in REVIEW_FAMILIES.items():
        entry = families[family]
        apxeval.line(entry["evidence"], f"{family} source and trace evidence")
        opportunities = entry["opportunities"]
        if not isinstance(opportunities, list):
            raise ValueError(f"{family} opportunities must be a list")
        for opportunity in opportunities:
            name = apxeval.line(opportunity["name"], f"{family} opportunity")
            status = opportunity["status"]
            if status == "skipped":
                apxeval.line(opportunity["reason"], f"{name} skip reason")
                continue
            if status != "evaluated":
                raise ValueError(f"graph opportunity remains unresolved: {name}")
            decision = opportunity["decision"]
            attempt = attempts.get(decision)
            if (attempt is None or attempt["pattern"] not in patterns
                    or decision in used_decisions):
                raise ValueError(f"{name} must cite a distinct, matching graph evaluation for this trace")
            if apxeval.digest(decision) != attempt["decision_sha256"]:
                raise ValueError(f"{name} graph evaluation has changed")
            used_decisions.add(decision)


def check(path, baseline, candidate, candidate_sha256):
    """Check provenance and recorded probe results before an end-to-end comparison."""
    proposal_sha256 = apxeval.digest(path)
    document = apxeval.read(path)
    if type(document["schema_version"]) is not int or document["schema_version"] != 1:
        raise ValueError("unsupported graph proposal schema version")
    pattern = document["pattern"]
    if not isinstance(pattern, str) or pattern not in MIN_REPLACED_CALLS:
        raise ValueError("unsupported graph optimization pattern")
    if (document["baseline_revision"] != baseline["revision"]
            or document["baseline_sha256"] != baseline["sha256"]
            or document["baseline_id"] != baseline["variant"]["id"]):
        raise ValueError("graph proposal refers to a different confirmed baseline")
    if document["baseline_env"] != baseline["variant"]["env"]:
        raise ValueError("graph proposal refers to a different baseline variant environment")
    if (document["candidate_sha256"] != candidate_sha256
            or document["candidate_id"] != candidate["id"]
            or document["candidate_env"] != candidate["env"]):
        raise ValueError("graph proposal refers to a different candidate variant")
    for key in ("phase", "boundary", "external_uses", "numerics", "state",
                "capture", "expected_savings", "added_costs"):
        apxeval.line(document[key], key)
    replaced = document["replaced_calls"]
    minimum = MIN_REPLACED_CALLS[pattern]
    if not isinstance(replaced, list) or len(replaced) < minimum:
        raise ValueError(f"{pattern} must identify at least {minimum} affected call site(s)")
    for call in replaced:
        apxeval.line(call, "replaced call")
    if len(set(replaced)) != len(replaced):
        raise ValueError("replaced calls must be distinct")
    files = {str(path): proposal_sha256}
    for key in ("trace", "probe"):
        entry = document[key]
        evidence = Path(entry["path"])
        if not evidence.is_absolute() or apxeval.digest(evidence) != entry["sha256"]:
            raise ValueError(f"graph {key} evidence is missing or has changed")
        files[str(evidence)] = entry["sha256"]
    probe_path = document["probe"]["path"]
    probe = apxeval.read(probe_path)
    if apxeval.digest(probe_path) != files[probe_path]:
        raise ValueError("graph probe changed while being checked")
    if probe["correct"] is not True or probe["baseline_id"] != document["baseline_id"]:
        raise ValueError("graph probe did not pass for the confirmed baseline")
    if (probe["baseline_sha256"] != baseline["sha256"]
            or probe["candidate_sha256"] != candidate_sha256
            or probe["baseline_env"] != document["baseline_env"]
            or probe["candidate_id"] != document["candidate_id"]
            or probe["candidate_env"] != document["candidate_env"]
            or type(probe["case_count"]) is not int or probe["case_count"] < 1):
        raise ValueError("graph probe did not cover the selected variants")
    return pattern, files
