"""Idempotent outcome feedback and transparent source-level trust updates."""
import json
from pathlib import Path

import evidence as ev

OUTCOME_PATH = Path(__file__).parent / "outcomes.jsonl"
PENALTY = 0.10
REWARD = 0.02
MIN_TRUST, MAX_TRUST = 0.10, 1.00


def list_outcomes():
    records = []
    if not OUTCOME_PATH.exists():
        return records
    with OUTCOME_PATH.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                item = json.loads(line)
                if isinstance(item, dict):
                    records.append(item)
            except json.JSONDecodeError:
                # Keep replay usable when an old/partial line is damaged.
                continue
    return records


def find_existing_outcome(incident_id):
    for item in list_outcomes():
        if item.get("incident_id") == incident_id:
            return item
    return None


def record_outcome(trace, outcome):
    """Record one outcome per incident; update only trace-linked sources."""
    if outcome not in {"FIXED", "FAILED"}:
        raise ValueError("Outcome must be FIXED or FAILED")
    incident_id = trace.get("incident_id")
    if not incident_id:
        raise ValueError("Trace is missing incident_id")
    existing = find_existing_outcome(incident_id)
    if existing:
        result = dict(existing)
        result["already_recorded"] = True
        return result

    action = trace.get("model_action")
    trust = ev.load_trust()
    before = dict(trust)
    attribution = []
    supporters = [e for e in trace.get("evidence", [])
                  if e.get("points_to") == action and e.get("status") == "available"]

    # Escalated cases do not update source trust: no action was approved/applied.
    if trace.get("final_decision") == "ESCALATE_TO_HUMAN":
        note = "Escalated to a human; source trust was not updated."
    else:
        delta = -PENALTY if outcome == "FAILED" else REWARD
        updated_sources = set()
        for item in supporters:
            source = item.get("source")
            if source not in trust:
                continue
            # FIX: Multiple metrics can come from one tool (e.g. CPU + memory
            # both use infra_monitor). Apply one trust update per source/incident,
            # not one penalty per metric, to avoid accidental double-counting.
            if source not in updated_sources:
                trust[source] = round(max(MIN_TRUST, min(MAX_TRUST, trust[source] + delta)), 4)
                updated_sources.add(source)
            attribution.append({
                "metric": item.get("metric"), "value": item.get("value"),
                "source": source, "action": action,
                "effect": "trust decreased" if outcome == "FAILED" else "trust increased",
            })
        ev.save_trust(trust)
        if outcome == "FAILED":
            note = ("Supporting evidence sources received a trust penalty; this is heuristic attribution, "
                    "not proof of causality." if supporters else
                    "The action failed, but no individual evidence source was linked to it; no source was penalized.")
        else:
            note = ("Supporting evidence sources received a small trust reward." if supporters else
                    "The action was marked fixed, but no supporting source was identified.")

    result = {
        "incident_id": incident_id, "predicted": action, "outcome": outcome,
        "correct": outcome == "FIXED", "note": note,
        "error_attribution": attribution,
        "trust_before": before, "trust_after": {k: round(v, 4) for k, v in trust.items()},
    }
    OUTCOME_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Single-process demo storage. Use a transactional database for concurrent deployments.
    with OUTCOME_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(result, ensure_ascii=False) + "\n")
        handle.flush()
    return result
