"""Decision pipeline, explanations, JSONL audit storage, replay and evidence graph."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import model
import evidence as ev

LOG_PATH = Path(__file__).parent / "audit_log.jsonl"
SCHEMA_VERSION = "1.2"
ACTION_TEXT = {"ROLLBACK": "undo the latest release", "RESTART": "restart the service", "IGNORE": "take no action"}
PHRASE = {"cpu": "CPU is {v}%", "memory": "memory is {v}%", "error_rate": "the error rate is {v}%",
          "latency_ms": "latency is {v} ms", "last_deploy_min": "the last deploy was {v} min ago",
          "db_metrics": "database health is {v}"}


def _join(items):
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _phrase(item):
    return PHRASE[item["metric"]].format(v=item["value"])


def explain(trace):
    """One plain-language paragraph: what, evidence for, evidence against, doubts, who decides."""
    action = trace["model_action"]
    support = sorted((e for e in trace["evidence"] if e.get("stance") == "supports"),
                     key=lambda e: e["trust"], reverse=True)
    against = sorted((e for e in trace["evidence"] if e.get("stance") == "contradicts"),
                     key=lambda e: e["trust"], reverse=True)
    text = f"Suggested action: {action} ({ACTION_TEXT[action]})."
    text += (f" Supporting signals: {_join([_phrase(e) for e in support[:3]])}." if support
             else " No available signal directly supports this action.")
    # FIX: contradicting evidence is now stated, not hidden.
    if against:
        text += f" Signals pointing elsewhere: {_join([_phrase(e) for e in against[:3]])}."
    if trace["conflicts"]:
        text += " Conflicts: " + "; ".join(trace["conflicts"]) + "."
    if trace["missing_info"]:
        text += " Missing data: " + ", ".join(trace["missing_info"]) + "."
    if trace["final_decision"] == "ESCALATE_TO_HUMAN":
        blocked = [p["rule"] for p in trace["policy_checks"] if not p["passed"]]
        text += (f" Decision score {trace['confidence']:.0%}. A human must approve this "
                 f"recommendation (rule not met: {'; '.join(blocked)}).")
    else:
        text += f" Decision score {trace['confidence']:.0%}; this is a recommendation, not an executed action."
    return text


def _model_fingerprint():
    """FIX: short hash of the model file, saved in every trace.
    Replay uses it to tell 'the model was retrained' apart from 'the trace was edited'."""
    try:
        return hashlib.sha256(model.MODEL_PATH.read_bytes()).hexdigest()[:12]
    except OSError:
        return "unavailable"


def _run_pipeline(incident, trust):
    """Pure decision logic with NO file writes.
    FIX: decide() and replay() share this one function, so a replay runs exactly the
    same code path as the original decision."""
    probs = model.predict(incident)
    action = next(iter(probs))
    evidence = ev.label_evidence(ev.build_evidence(incident, trust), action)
    missing = ev.find_missing(incident)
    conflicts = ev.find_conflicts(incident, probs, evidence)
    breakdown = ev.explain_confidence(probs, action, evidence, conflicts, missing)
    confidence = breakdown["final_confidence"]
    policy = ev.check_policy(incident, action, confidence, missing, conflicts)
    final = action if all(item["passed"] for item in policy) else "ESCALATE_TO_HUMAN"
    trace = {
        "schema_version": SCHEMA_VERSION, "incident_id": incident["incident_id"],
        "input": incident,
        # FIX: store the exact trust scores and model used, so the decision can be replayed later.
        "trust_snapshot": {k: round(float(v), 4) for k, v in trust.items()},
        "model_version": _model_fingerprint(),
        "model_probs": probs, "model_action": action,
        "evidence": evidence, "conflicts": conflicts, "missing_info": missing,
        "confidence": confidence, "confidence_breakdown": breakdown,
        "policy_checks": policy, "final_decision": final,
        "execution_status": "not_executed",
    }
    trace["explanation"] = explain(trace)
    return trace


def decide(incident):
    """Validate, decide, and save the audit trace."""
    ev.validate_incident(incident)
    trace = _run_pipeline(incident, ev.load_trust())
    trace["timestamp"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    save_trace(trace)
    return trace


# ---------------------------------------------------------------- replay
_COMPARED = ("model_action", "final_decision", "confidence", "conflicts",
             "missing_info", "policy_checks", "model_probs")


def _normalize(value):
    """Round floats so harmless float noise is not reported as a difference."""
    if isinstance(value, float):
        return round(value, 9)
    if isinstance(value, dict):
        return {k: _normalize(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_normalize(v) for v in value]
    return value


def _evidence_core(trace):
    return [[e.get("metric"), e.get("value"), e.get("source"),
             round(float(e.get("trust", 0)), 4), e.get("points_to")]
            for e in trace.get("evidence", [])]


def replay(trace):
    """FIX: real replay. Re-run the saved input with the trust scores SAVED in the trace
    and compare with what was recorded. Writes nothing.
    identical=True means: same input + same saved trust + same logic = same decision."""
    result = {"incident_id": trace.get("incident_id"), "identical": False, "differences": [],
              "error": None, "model_changed": None, "note": ""}
    try:
        incident = trace["input"]
        ev.validate_incident(incident)
        snapshot = trace.get("trust_snapshot") or {e["source"]: e["trust"] for e in trace["evidence"]}
        trust = dict(ev.DEFAULT_TRUST)
        trust.update({k: float(v) for k, v in snapshot.items() if k in ev.DEFAULT_TRUST})
        fresh = _run_pipeline(incident, trust)
    except (KeyError, TypeError, ValueError) as exc:
        result["error"] = f"This trace could not be replayed: {exc}"
        result["note"] = result["error"]
        return result

    for field in _COMPARED:
        if _normalize(trace.get(field)) != _normalize(fresh[field]):
            result["differences"].append(
                {"field": field, "saved": trace.get(field), "replayed": fresh[field]})
    if _evidence_core(trace) != _evidence_core(fresh):
        result["differences"].append({"field": "evidence", "saved": _evidence_core(trace),
                                      "replayed": _evidence_core(fresh)})

    saved_version = trace.get("model_version")
    result["saved_model_version"] = saved_version
    result["current_model_version"] = fresh["model_version"]
    result["model_changed"] = None if saved_version is None else saved_version != fresh["model_version"]
    result["identical"] = not result["differences"]

    if result["identical"]:
        result["note"] = "Same input, same saved trust scores and same logic produced the same decision."
        if result["model_changed"]:
            result["note"] += " (The model file was rebuilt since, but gives the same answer.)"
    elif result["model_changed"]:
        result["note"] = "The model file changed after this decision, so a different result is expected."
    elif saved_version is None:
        result["note"] = "Older trace without a model fingerprint, so the cause of the difference is unknown."
    else:
        result["note"] = "Unexpected difference: the saved trace was edited, or the decision logic changed."
    return result


def replay_all(limit=200):
    return [replay(t) for t in load_traces(limit)]


# ---------------------------------------------------------------- storage
def save_trace(trace):
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(trace, ensure_ascii=False) + "\n")
        handle.flush()


def load_traces(limit=100):
    traces = []
    if not LOG_PATH.exists():
        return traces
    with LOG_PATH.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                item = json.loads(line)
                if isinstance(item, dict):
                    traces.append(item)
            except json.JSONDecodeError:
                continue  # skip a damaged line instead of breaking the whole history
    return traces[-max(1, int(limit)):]


def to_dot(trace):
    """Build a provenance graph with escaped labels from incident data."""
    def esc(value):
        return str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")
    action = trace["model_action"]
    lines = ['digraph G { rankdir=LR; graph [fontname="Arial"]; node [shape=box, style=rounded, fontname="Arial"];']
    for item in trace["evidence"]:
        stance = item.get("stance", "neutral")
        # green = supports the recommendation, red = contradicts it, gray = neutral / missing
        color = {"supports": "green", "contradicts": "red"}.get(stance, "gray")
        label = (f"{item['metric']}={item['value']}\\n{item['source']} (trust {item['trust']:.2f})"
                 f"\\n{stance}")
        lines.append(f'{item["id"]} [label="{esc(label)}", color={color}];')
        if item["status"] == "available":
            lines.append(f'{item["id"]} -> model [color={color}];')
        else:
            lines.append(f'{item["id"]} -> model [style=dashed, color=gray, label="missing"];')
    lines.append(f'model [label="Model: {esc(action)}\\nmodel probability {trace["confidence_breakdown"]["model_probability"]:.1%}", shape=ellipse];')
    lines.append(f'final [label="RECOMMENDATION: {esc(trace["final_decision"])}\\nscore {trace["confidence"]:.1%}", shape=doubleoctagon];')
    lines.append("model -> final;")
    for index, conflict in enumerate(trace["conflicts"]):
        lines.append(f'c{index} [label="CONFLICT: {esc(conflict)}", color=red, fontcolor=red];')
        lines.append(f"c{index} -> model [color=red, style=dashed];")
    lines.append("}")
    return "\n".join(lines)
