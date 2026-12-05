"""Streamlit dashboard for TrustChain AI. Run: streamlit run app.py"""
import json
from uuid import uuid4

import pandas as pd
import streamlit as st

import audit
import evidence as ev
import feedback
import model

st.set_page_config(page_title="TrustChain AI", layout="wide")
st.title("TrustChain AI — Self-Auditing Decision Engine")
st.caption("Recommends an action, shows the evidence for and against it, admits when it is "
           "unsure, and learns from what happens next.")

CAUTION_BELOW = 0.60  # UI only: scores between 0.50 (policy gate) and 0.60 get a yellow banner


def pct(value):
    return "n/a" if value is None else f"{value:.1%}"


EXAMPLES = {
    "Bad deploy": dict(service="checkout", cpu=90, memory=55, error_rate=14.0, latency_ms=600, last_deploy_min=10, db_metrics="ok"),
    "Memory leak": dict(service="search", cpu=55, memory=95, error_rate=3.0, latency_ms=300, last_deploy_min=600, db_metrics="ok"),
    "Normal day": dict(service="search", cpu=20, memory=40, error_rate=0.5, latency_ms=100, last_deploy_min=900, db_metrics="ok"),
    "Conflicting signals": dict(service="checkout", cpu=20, memory=55, error_rate=14.0, latency_ms=300, last_deploy_min=10, db_metrics="missing"),
    "Payments rule": dict(service="payments", cpu=55, memory=95, error_rate=3.0, latency_ms=300, last_deploy_min=600, db_metrics="ok"),
    "Missing telemetry": dict(service="checkout", cpu=90, memory=None, error_rate=14.0, latency_ms=None, last_deploy_min=10, db_metrics="missing"),
}
for key, value in EXAMPLES["Conflicting signals"].items():
    st.session_state.setdefault(key, value)
st.session_state.setdefault("trace", None)
st.session_state.setdefault("result", None)
st.session_state.setdefault("missing_memory", False)
st.session_state.setdefault("missing_latency", False)


def load_example(name):
    selected = EXAMPLES[name]
    for key, value in selected.items():
        # Slider widgets cannot hold None; separate toggles represent absent telemetry.
        if key == "memory":
            st.session_state[key] = 50 if value is None else value
        elif key == "latency_ms":
            st.session_state[key] = 200 if value is None else value
        else:
            st.session_state[key] = value
    st.session_state["missing_memory"] = selected.get("memory") is None
    st.session_state["missing_latency"] = selected.get("latency_ms") is None
    st.session_state["trace"] = None
    st.session_state["result"] = None


# =====================================================================
# TAB 1: make and inspect one decision
# =====================================================================
def decision_page():
    sidebar = st.sidebar
    sidebar.header("Try a scenario")
    for name in EXAMPLES:
        sidebar.button(name, on_click=load_example, args=(name,))
    sidebar.header("Incident inputs")
    incident = {
        "service": sidebar.selectbox("Service (which app part broke)", ["checkout", "search", "payments"], key="service"),
        "cpu": sidebar.slider("CPU %", 0, 100, key="cpu"),
        "memory": sidebar.slider("Memory %", 0, 100, key="memory"),
        "error_rate": sidebar.slider("Error rate %", 0.0, 25.0, step=0.1, key="error_rate"),
        "latency_ms": sidebar.slider("Latency (ms)", 10, 2000, key="latency_ms"),
        "last_deploy_min": sidebar.slider("Minutes since last deploy", 1, 1500, key="last_deploy_min"),
        "db_metrics": sidebar.selectbox("Database health", ["ok", "slow", "missing"], key="db_metrics"),
    }
    # FIX: sliders cannot represent absent telemetry, so explicit toggles let a judge
    # test genuinely missing metrics without inventing values.
    col_a, col_b = sidebar.columns(2)
    if col_a.checkbox("Memory unavailable", key="missing_memory"):
        incident["memory"] = None
    if col_b.checkbox("Latency unavailable", key="missing_latency"):
        incident["latency_ms"] = None

    if sidebar.button("Analyze incident", type="primary"):
        incident["incident_id"] = f"INC-{uuid4().hex[:10].upper()}"
        try:
            with st.spinner("Analyzing evidence and checking policy..."):
                st.session_state["trace"] = audit.decide(incident)
                st.session_state["result"] = None
        except (ValueError, RuntimeError, OSError) as exc:
            st.session_state["trace"] = None
            st.error(f"Incident analysis could not complete: {exc}")
        except Exception as exc:
            st.session_state["trace"] = None
            st.error("Unexpected analysis error. Check the terminal logs and model setup.")
            st.exception(exc)
    if sidebar.button("Reset source trust"):
        ev.reset_trust()
        sidebar.success("Source trust scores reset to their defaults.")

    trace = st.session_state.get("trace")
    if not trace:
        st.info("Choose a scenario on the left (or adjust the inputs), then select **Analyze incident**.")
        return

    # --- three-level banner: green / yellow / red, then the plain-language reason ---
    final, score = trace["final_decision"], trace["confidence"]
    if final == "ESCALATE_TO_HUMAN":
        st.error(f"HUMAN REVIEW REQUIRED — the model suggests {trace['model_action']} "
                 f"(decision score {score:.0%}), but a safety rule or low score blocks it.")
    elif score >= CAUTION_BELOW:
        st.success(f"RECOMMENDATION: {final} — decision score {score:.0%}. No action has been executed.")
    else:
        st.warning(f"CAUTION: {final} passes the safety rules, but the score is only {score:.0%}. "
                   "Review before acting. No action has been executed.")
    st.markdown(f"**Why:** {trace['explanation']}")
    st.caption(f"Incident {trace['incident_id']} · {trace['timestamp']} · Execution status: {trace['execution_status']}")

    breakdown = trace["confidence_breakdown"]
    k = st.columns(3)
    k[0].metric("Evidence supporting", breakdown["supporting_evidence_count"])
    k[1].metric("Evidence contradicting", breakdown["contradicting_evidence_count"])
    k[2].metric("Signals missing", len(trace["missing_info"]))

    left, right = st.columns(2)
    with left:
        st.subheader("Model probabilities")
        st.bar_chart(pd.Series(trace["model_probs"], name="model probability"))

        st.subheader("Decision-score breakdown")
        st.dataframe(pd.DataFrame([
            {"component": "Raw model probability", "value": breakdown["model_probability"]},
            {"component": "Conflict penalty", "value": breakdown["conflict_penalty"]},
            {"component": "Missing-information penalty", "value": breakdown["missing_info_penalty"]},
            {"component": "Contradiction penalty", "value": breakdown["contradiction_penalty"]},
            {"component": "Average source trust", "value": breakdown["average_source_trust"]},
            {"component": "Evidence alignment", "value": breakdown["evidence_alignment"]},
            {"component": "Evidence factor", "value": breakdown["evidence_factor"]},
            {"component": "Final heuristic decision score", "value": breakdown["final_confidence"]},
        ]), hide_index=True)
        st.caption(breakdown["interpretation"])

        st.subheader("Evidence provenance")
        frame = pd.DataFrame(trace["evidence"])
        frame["value"] = frame["value"].astype(str)          # mixed numbers/text break the table renderer
        frame["points_to"] = frame["points_to"].fillna("-")
        st.dataframe(frame[["metric", "value", "source", "trust", "stance", "influence", "points_to"]],
                     hide_index=True)
        st.caption("Stance is judged against the recommended action. Influence is a trust-weighted "
                   "evidence weight (+ supports, - contradicts); it is not proof of causality.")

        st.subheader("Conflicts and missing information")
        for conflict in trace["conflicts"]:
            st.error(conflict)
        for missing in trace["missing_info"]:
            st.warning(f"Missing: {missing}")
        if not trace["conflicts"] and not trace["missing_info"]:
            st.success("No detected conflicts or missing signals.")

        st.subheader("Policy checks")
        for check in trace["policy_checks"]:
            (st.success if check["passed"] else st.error)(f"{'PASS' if check['passed'] else 'BLOCK'} — {check['rule']}")
    with right:
        st.subheader("Evidence graph")
        st.caption("Green supports the recommendation, red contradicts it, gray is neutral or missing.")
        st.graphviz_chart(audit.to_dot(trace))
        st.subheader("Machine-readable audit trace")
        st.json(trace, expanded=False)
        st.download_button("Download JSON trace", json.dumps(trace, indent=2),
                           file_name=f"{trace['incident_id']}_trace.json", mime="application/json")

    st.divider()
    st.subheader("Outcome feedback — did the recommendation fix the incident?")
    st.caption("Record the outcome once per incident. A failure lowers the trust of the sources that "
               "supported the action. This is heuristic attribution, not proof of causality.")
    existing = feedback.find_existing_outcome(trace["incident_id"])
    if existing:
        st.info(f"Outcome already recorded: {existing['outcome']}. Duplicate updates are blocked.")
    else:
        blocked = trace["final_decision"] == "ESCALATE_TO_HUMAN"
        c1, c2, _ = st.columns([1, 1, 4])
        clicked = None
        if c1.button("Mark FIXED", disabled=blocked):
            clicked = "FIXED"
        if c2.button("Mark FAILED", disabled=blocked):
            clicked = "FAILED"
        if blocked:
            st.caption("Escalated decisions are decided by a human, so they do not change source trust.")
        if clicked:
            st.session_state["result"] = feedback.record_outcome(trace, clicked)
            st.rerun()  # redraw so the buttons are replaced by the "already recorded" notice

    result = st.session_state.get("result")
    if result:
        st.write(f"**Predicted:** {result['predicted']} · **Outcome:** {result['outcome']}")
        st.write(result["note"])
        if result["error_attribution"]:
            st.dataframe(pd.DataFrame(result["error_attribution"]), hide_index=True)
        st.write("**Source trust before → after**")
        st.dataframe(pd.DataFrame([{"source": source, "before": value,
                                    "after": result["trust_after"].get(source, value)}
                                   for source, value in result["trust_before"].items()]), hide_index=True)
    st.subheader("Current source trust")
    st.bar_chart(pd.Series(ev.load_trust(), name="trust"))


# =====================================================================
# TAB 2: model metrics (how good is the decision model itself?)
# =====================================================================
def metrics_page():
    try:
        metrics = model.load_metrics()
    except Exception as exc:
        st.error(f"Model metrics unavailable: {exc}")
        return
    st.caption(f"Held-out evaluation: {metrics['test_size']} synthetic incidents; "
               f"{metrics['train_size']} used for training.")
    columns = st.columns(4)
    for column, label, key in zip(columns, ["Accuracy", "Precision", "Recall", "F1"],
                                  ["accuracy", "macro_precision", "macro_recall", "macro_f1"]):
        column.metric(label, pct(metrics[key]))
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Per-action metrics")
        st.dataframe(pd.DataFrame(metrics["per_class"]).T.style.format(
            {"precision": "{:.1%}", "recall": "{:.1%}", "f1": "{:.1%}", "support": "{:.0f}"}))
    with c2:
        st.subheader("Confusion matrix")
        st.dataframe(pd.DataFrame(metrics["confusion"]).T)
        st.caption("Rows = true action, columns = model guess.")
    st.subheader("Probability calibration diagnostics")
    st.write(f"Multiclass Brier score: **{metrics['multiclass_brier_score']:.4f}** · "
             f"Top-label ECE: **{metrics['top_label_ece']:.4f}** · Log loss: **{metrics['log_loss']:.4f}**")
    st.caption(metrics["calibration_method"])
    st.warning("These metrics use synthetic data with clear patterns. They do not establish "
               "real-world accuracy or calibration.")


# =====================================================================
# TAB 3: history and real replay
# =====================================================================
def show_replay(result):
    if result.get("error"):
        st.error(result["error"])
        return
    if result["identical"]:
        st.success(f"IDENTICAL — {result['note']}")
    else:
        st.error(f"DIFFERENT — {result['note']}")
        st.dataframe(pd.DataFrame([{"field": d["field"], "saved": json.dumps(d["saved"]),
                                    "replayed": json.dumps(d["replayed"])}
                                   for d in result["differences"]]), hide_index=True)


def audit_replay_page():
    st.subheader("Decision history and replay")
    traces = audit.load_traces(limit=200)
    outcomes = {item.get("incident_id"): item for item in feedback.list_outcomes()}
    if not traces:
        st.info("No audit records yet. Analyze an incident to create the first trace.")
        return
    rows = []
    for item in reversed(traces):
        outcome = outcomes.get(item.get("incident_id"), {})
        rows.append({"incident_id": item.get("incident_id"), "timestamp": item.get("timestamp"),
                     "predicted": item.get("model_action"), "final_decision": item.get("final_decision"),
                     "decision_score": item.get("confidence"),
                     "outcome": outcome.get("outcome", "Not recorded")})
    st.dataframe(pd.DataFrame(rows), hide_index=True)

    ids = [item.get("incident_id") for item in reversed(traces)]
    selected = st.selectbox("Inspect an incident", ids)
    chosen = next(item for item in traces if item.get("incident_id") == selected)
    st.json(chosen, expanded=False)
    st.download_button("Download selected audit record", json.dumps(chosen, indent=2),
                       file_name=f"{selected}_audit.json", mime="application/json")
    if selected in outcomes:
        st.subheader("Recorded outcome")
        st.json(outcomes[selected], expanded=False)

    st.subheader("Replay")
    st.caption("Re-runs the saved input with the trust scores and model version saved in the trace, "
               "then checks that the same decision comes out. Nothing is written.")
    c1, c2, _ = st.columns([1, 1, 3])
    try:
        if c1.button("Replay this decision"):
            show_replay(audit.replay(chosen))
        if c2.button(f"Replay all {len(traces)} decisions"):
            results = audit.replay_all(limit=200)
            same = sum(r["identical"] for r in results)
            (st.success if same == len(results) else st.warning)(
                f"{same} of {len(results)} stored decisions replay identically.")
            bad = [r for r in results if not r["identical"]]
            if bad:
                st.dataframe(pd.DataFrame([{"incident_id": r["incident_id"], "note": r["note"]}
                                           for r in bad]), hide_index=True)
    except RuntimeError as exc:
        st.error(f"Replay could not run: {exc}")


# =====================================================================
# TAB 4: the problem, what is different, and honest limits
# =====================================================================
def why_page():
    st.subheader("The problem")
    st.write("Teams are starting to let AI recommend or even apply fixes to servers. A wrong fix can cause "
             "an outage, and most AI systems cannot say **why** they chose an action, **how sure** they "
             "are, or **learn** from their mistakes.")

    st.subheader("What TrustChain does differently")
    st.dataframe(pd.DataFrame({
        "Capability": ["Explains each decision", "Shows evidence for and against",
                       "Finds conflicting and missing signals", "Decision score",
                       "Asks a human when unsure or a rule blocks it", "Learns from real outcomes",
                       "Audit trail and replay"],
        "Plain ML model": ["No", "No", "No", "Raw probability only", "No", "No", "No"],
        "TrustChain": ["Yes: plain sentence and evidence graph",
                       "Yes: stance and trust-weighted influence per signal", "Yes",
                       "Heuristic score adjusted for conflicts, gaps, contradictions and source trust "
                       "(not a calibrated probability)",
                       "Yes: four policy gates",
                       "Yes: one trust update per source per incident, duplicates blocked",
                       "Yes: JSON trace per decision, replayed from its saved trust scores"],
    }), hide_index=True)

    st.subheader("How it works")
    st.graphviz_chart('''digraph G { rankdir=LR; node [shape=box, style=rounded];
      A [label="Incident"]; B [label="ML prediction"]; C [label="Evidence + provenance"];
      D [label="Conflict / missing data"]; E [label="Decision score"]; F [label="Policy gates"];
      G [label="Recommendation\\nor human review"]; H [label="Audit trace"];
      I [label="Observed outcome"]; J [label="Source trust update"]; K [label="Replay"];
      A->B->C->D->E->F->G->H; G->I->J; J->C [style=dashed, label="learns"]; H->K [style=dashed]; }''')

    st.subheader("Prototype today vs production next")
    st.dataframe(pd.DataFrame({
        "Part": ["Data", "Storage", "Serving", "Model", "Actions"],
        "Today (built)": ["Simulated incidents (CSV)", "JSON / JSONL files", "Streamlit dashboard",
                          "Calibrated Random Forest on simulated data", "Recommends only"],
        "Next (not built yet)": ["Live metrics from Datadog / Prometheus", "A transactional database",
                                 "An API endpoint returning the JSON trace",
                                 "Retrain on real incident history",
                                 "Trigger rollback / restart through CI/CD, with human approval"],
    }), hide_index=True)

    st.subheader("Prototype boundaries")
    st.info("Training data is synthetic. Feedback attribution is heuristic. JSONL storage is for a "
            "single-process demo. No rollback or restart is executed. A production deployment would "
            "need real telemetry, transactional storage, authentication and access controls.")


tab1, tab2, tab3, tab4 = st.tabs(["Decision", "Model Metrics", "Audit Replay", "About"])
with tab1:
    decision_page()
with tab2:
    metrics_page()
with tab3:
    audit_replay_page()
with tab4:
    why_page()
