"""Evidence provenance, source trust, conflict detection and policy checks."""
import json
import os
import tempfile
from pathlib import Path

TRUST_PATH = Path(__file__).parent / "trust.json"

SOURCES = {
    "cpu": "infra_monitor",
    "memory": "infra_monitor",
    "error_rate": "app_logs",
    "latency_ms": "apm_tool",
    "last_deploy_min": "ci_cd",
    "db_metrics": "db_monitor",
}
DEFAULT_TRUST = {
    "infra_monitor": 0.90, "app_logs": 0.95, "apm_tool": 0.85,
    "ci_cd": 0.95, "db_monitor": 0.90,
}
NUMERIC_RANGES = {
    "cpu": (0, 100), "memory": (0, 100), "error_rate": (0, 100),
    "latency_ms": (0, 120000), "last_deploy_min": (0, 525600),
}


def _atomic_write(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def load_trust():
    """Load valid source scores; recover safely from missing/corrupt JSON."""
    if not TRUST_PATH.exists():
        return dict(DEFAULT_TRUST)
    try:
        data = json.loads(TRUST_PATH.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Trust data must be a JSON object")
        trust = dict(DEFAULT_TRUST)
        for source in DEFAULT_TRUST:
            value = data.get(source)
            # bool is an int subclass, but is not a meaningful trust score.
            if isinstance(value, (int, float)) and not isinstance(value, bool) and 0.1 <= value <= 1.0:
                trust[source] = float(value)
        return trust
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return dict(DEFAULT_TRUST)


def save_trust(trust):
    clean = dict(DEFAULT_TRUST)
    for source in DEFAULT_TRUST:
        value = trust.get(source, DEFAULT_TRUST[source])
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not 0.1 <= value <= 1.0:
            raise ValueError(f"Invalid trust score for {source}")
        clean[source] = round(float(value), 4)
    _atomic_write(TRUST_PATH, json.dumps(clean, indent=2) + "\n")


def reset_trust():
    save_trust(DEFAULT_TRUST)


def points_to(metric, value):
    """Return the action suggested by a signal, or None when neutral."""
    if value is None:
        return None
    if metric == "cpu":
        return "ROLLBACK" if value >= 70 else "IGNORE" if value < 40 else None
    if metric == "memory":
        return "RESTART" if value >= 85 else "IGNORE" if value <= 60 else None
    if metric == "error_rate":
        return "ROLLBACK" if value >= 8 else "IGNORE" if value <= 1.5 else None
    if metric == "latency_ms":
        return "ROLLBACK" if value >= 300 else "IGNORE" if value <= 150 else None
    if metric == "last_deploy_min":
        return "ROLLBACK" if value <= 60 else None
    if metric == "db_metrics":
        return "RESTART" if value == "slow" else "IGNORE" if value == "ok" else None
    return None


def find_missing(incident):
    missing = []
    for metric in SOURCES:
        value = incident.get(metric)
        if value is None or value == "" or (metric == "db_metrics" and value == "missing"):
            missing.append(metric)
    return missing


def validate_incident(incident):
    """Validate supplied values; missing signals are allowed and audited."""
    if not isinstance(incident, dict):
        raise ValueError("Incident must be an object")
    service = incident.get("service")
    if service not in ("checkout", "search", "payments"):
        raise ValueError("Service must be checkout, search, or payments")
    if not isinstance(incident.get("incident_id"), str) or not incident["incident_id"].strip():
        raise ValueError("incident_id must be a non-empty string")
    for metric, (low, high) in NUMERIC_RANGES.items():
        value = incident.get(metric)
        if value is None or value == "":
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{metric} must be numeric")
        if not low <= value <= high:
            raise ValueError(f"{metric} must be between {low} and {high}")
    db_value = incident.get("db_metrics")
    if db_value not in ("ok", "slow", "missing", None, ""):
        raise ValueError("db_metrics must be ok, slow, or missing")
    return True


def build_evidence(incident, trust):
    evidence = []
    for n, (metric, source) in enumerate(SOURCES.items(), start=1):
        value = incident.get(metric)
        is_missing = value is None or value == "" or (metric == "db_metrics" and value == "missing")
        suggestion = None if is_missing else points_to(metric, value)
        evidence.append({
            "id": f"e{n}", "metric": metric, "value": value,
            "source": source, "trust": round(float(trust.get(source, DEFAULT_TRUST[source])), 4),
            "status": "missing" if is_missing else "available",
            "points_to": suggestion,
        })
    return evidence


def label_evidence(evidence, action):
    """FIX: stance is judged against the ACTION THE MODEL CHOSE.

    Before, any signal that pointed at *some* action was called "supports", even
    when it pointed away from the recommendation (e.g. memory=55% points to IGNORE
    while the model says ROLLBACK). Now:
      supports    -> signal points to the chosen action   (influence = +trust)
      contradicts -> signal points to a different action  (influence = -trust)
      neutral     -> signal is available but not decisive (influence = 0)
      missing     -> signal was not received              (influence = 0)
    `influence` is a trust-weighted evidence weight, not proof of causality.
    """
    for item in evidence:
        if item["status"] != "available":
            item["stance"], item["influence"] = "missing", 0.0
        elif item["points_to"] is None:
            item["stance"], item["influence"] = "neutral", 0.0
        elif item["points_to"] == action:
            item["stance"], item["influence"] = "supports", round(item["trust"], 4)
        else:
            item["stance"], item["influence"] = "contradicts", round(-item["trust"], 4)
    return evidence


def find_conflicts(incident, probs, evidence=None):
    conflicts = []
    if incident.get("error_rate") is not None and incident.get("cpu") is not None:
        if incident["error_rate"] >= 8 and incident["cpu"] < 30:
            conflicts.append("High error rate but low CPU (signals disagree)")
    if incident.get("last_deploy_min") is not None and incident.get("error_rate") is not None:
        if incident["last_deploy_min"] <= 60 and incident["error_rate"] <= 1.5:
            conflicts.append("Recent deploy but no errors (signals disagree)")
    ranked = sorted(probs.values(), reverse=True)
    if len(ranked) >= 2 and ranked[0] - ranked[1] < 0.15:
        conflicts.append("Model is torn between two actions")
    if evidence:
        suggested = {e["points_to"] for e in evidence if e["points_to"]}
        if len(suggested) > 1:
            conflicts.append("Evidence sources recommend different actions")
    return conflicts


def explain_confidence(probs, action, evidence, conflicts, missing):
    """Transparent heuristic confidence; it is not a calibrated probability."""
    model_prob = float(probs[action])
    available = [e for e in evidence if e["status"] == "available"]
    supporting = [e for e in available if e["points_to"] == action]
    contradicting = [e for e in available if e["points_to"] and e["points_to"] != action]
    neutral = [e for e in available if e["points_to"] is None]
    pool = available or evidence
    avg_trust = (sum(e["trust"] for e in pool) / len(pool)) if pool else 0.0
    total_weight = sum(e["trust"] for e in available)
    alignment = ((sum(e["trust"] for e in supporting) + 0.5 * sum(e["trust"] for e in neutral)) / total_weight
                 if total_weight else 0.0)
    conflict_penalty = min(0.30, 0.08 * len(conflicts))
    missing_penalty = min(0.30, 0.06 * len(missing))
    contradiction_penalty = min(0.20, 0.05 * len(contradicting))
    evidence_factor = 0.65 + 0.35 * alignment if available else 0.5
    adjusted = max(0.0, model_prob - conflict_penalty - missing_penalty - contradiction_penalty)
    final_confidence = max(0.0, min(1.0, adjusted * avg_trust * evidence_factor))
    return {
        "model_probability": round(model_prob, 4),
        "conflict_penalty": round(conflict_penalty, 4),
        "missing_info_penalty": round(missing_penalty, 4),
        "contradiction_penalty": round(contradiction_penalty, 4),
        "supporting_evidence_count": len(supporting),
        "contradicting_evidence_count": len(contradicting),
        "neutral_evidence_count": len(neutral),
        "average_source_trust": round(avg_trust, 4),
        "evidence_alignment": round(alignment, 4),
        "evidence_factor": round(evidence_factor, 4),
        "final_confidence": round(final_confidence, 4),
        "interpretation": "Heuristic decision score; not a calibrated probability of correctness.",
    }


def check_policy(incident, action, confidence, missing=None, conflicts=None):
    checks = [
        {"rule": "decision confidence >= 0.50", "passed": confidence >= 0.50},
        {"rule": "never auto-restart payments", "passed": not (incident.get("service") == "payments" and action == "RESTART")},
        {"rule": "required telemetry is sufficiently complete", "passed": len(missing or []) <= 1},
        {"rule": "no unresolved evidence conflict", "passed": len(conflicts or []) < 2},
    ]
    return checks
