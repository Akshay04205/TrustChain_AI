"""Focused regression tests for the TrustChain decision and feedback workflow."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import audit
import evidence
import feedback
import model


class TrustChainTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.trust_path = self.root / "trust.json"
        self.outcome_path = self.root / "outcomes.jsonl"
        self.audit_path = self.root / "audit_log.jsonl"
        self.patches = [
            patch.object(evidence, "TRUST_PATH", self.trust_path),
            patch.object(feedback, "OUTCOME_PATH", self.outcome_path),
            patch.object(audit, "LOG_PATH", self.audit_path),
            patch.object(evidence, "load_trust", wraps=evidence.load_trust),
        ]
        for item in self.patches:
            item.start()
        self.addCleanup(self.cleanup)

    def cleanup(self):
        for item in reversed(self.patches):
            item.stop()
        self.temp.cleanup()

    def incident(self, **updates):
        result = {"incident_id": "INC-TEST-001", "service": "checkout", "cpu": 90,
                  "memory": 55, "error_rate": 14.0, "latency_ms": 600,
                  "last_deploy_min": 10, "db_metrics": "ok"}
        result.update(updates)
        return result

    def test_trust_corruption_recovers_defaults(self):
        self.trust_path.write_text("{bad json", encoding="utf-8")
        self.assertEqual(evidence.load_trust(), evidence.DEFAULT_TRUST)

    def test_validation_rejects_out_of_range(self):
        with self.assertRaises(ValueError):
            evidence.validate_incident(self.incident(cpu=150))

    def test_missing_metrics_are_preserved_in_evidence(self):
        item = self.incident(memory=None, db_metrics="missing")
        missing = evidence.find_missing(item)
        records = evidence.build_evidence(item, evidence.DEFAULT_TRUST)
        self.assertIn("memory", missing)
        self.assertIn("db_metrics", missing)
        self.assertEqual(next(x for x in records if x["metric"] == "memory")["status"], "missing")

    def test_model_probability_sorting_uses_full_precision(self):
        class FakeModel:
            classes_ = ["ROLLBACK", "RESTART", "IGNORE"]
            def predict_proba(self, _):
                return [[0.501, 0.504, 0.001]]
        with patch.object(model, "load_model", return_value=FakeModel()):
            result = model.predict(self.incident())
        self.assertEqual(next(iter(result)), "RESTART")

    def test_feedback_is_idempotent(self):
        trace = {"incident_id": "INC-IDEMPOTENT", "model_action": "ROLLBACK",
                 "final_decision": "ROLLBACK", "evidence": [
                     {"metric": "cpu", "value": 90, "source": "infra_monitor", "points_to": "ROLLBACK", "status": "available"}]}
        first = feedback.record_outcome(trace, "FAILED")
        after_first = evidence.load_trust()
        second = feedback.record_outcome(trace, "FAILED")
        after_second = evidence.load_trust()
        self.assertFalse(first.get("already_recorded", False))
        self.assertTrue(second["already_recorded"])
        self.assertEqual(after_first, after_second)

    def test_feedback_updates_shared_source_only_once(self):
        trace = {"incident_id": "INC-SHARED-SOURCE", "model_action": "ROLLBACK",
                 "final_decision": "ROLLBACK", "evidence": [
                     {"metric": "cpu", "value": 90, "source": "infra_monitor", "points_to": "ROLLBACK", "status": "available"},
                     {"metric": "latency_ms", "value": 600, "source": "apm_tool", "points_to": "ROLLBACK", "status": "available"},
                     {"metric": "memory", "value": 55, "source": "infra_monitor", "points_to": "ROLLBACK", "status": "available"}]}
        before = evidence.load_trust()
        result = feedback.record_outcome(trace, "FAILED")
        self.assertAlmostEqual(result["trust_after"]["infra_monitor"], before["infra_monitor"] - 0.10)
        self.assertAlmostEqual(result["trust_after"]["apm_tool"], before["apm_tool"] - 0.10)

    def test_escalated_feedback_does_not_change_trust(self):
        trace = {"incident_id": "INC-ESCALATED", "model_action": "RESTART",
                 "final_decision": "ESCALATE_TO_HUMAN", "evidence": [
                     {"metric": "memory", "value": 95, "source": "infra_monitor", "points_to": "RESTART", "status": "available"}]}
        before = evidence.load_trust()
        result = feedback.record_outcome(trace, "FAILED")
        self.assertEqual(before, evidence.load_trust())
        self.assertIn("not updated", result["note"])

    def test_audit_graph_escapes_untrusted_label(self):
        trace = {"model_action": "IGNORE", "confidence": 0.5,
                 "confidence_breakdown": {"model_probability": 0.5}, "final_decision": "IGNORE",
                 "evidence": [{"id": "e1", "metric": "cpu", "value": 'x";bad', "source": "infra_monitor", "trust": 0.9, "points_to": None, "status": "available", "stance": "neutral"}],
                 "conflicts": []}
        dot = audit.to_dot(trace)
        self.assertIn('x\\";bad', dot)


    # ---------------------------------------------------------------- stance
    def test_stance_is_relative_to_chosen_action(self):
        # FIX: memory=55 points to IGNORE, so under a ROLLBACK decision it CONTRADICTS.
        item = self.incident(latency_ms=None)
        records = evidence.build_evidence(item, evidence.DEFAULT_TRUST)
        labelled = {x["metric"]: x for x in evidence.label_evidence(records, "ROLLBACK")}
        self.assertEqual(labelled["cpu"]["stance"], "supports")
        self.assertGreater(labelled["cpu"]["influence"], 0)
        self.assertEqual(labelled["memory"]["stance"], "contradicts")
        self.assertLess(labelled["memory"]["influence"], 0)
        self.assertEqual(labelled["latency_ms"]["stance"], "missing")
        self.assertEqual(labelled["latency_ms"]["influence"], 0)

    # ---------------------------------------------------------------- replay
    def test_replay_is_identical(self):
        trace = audit.decide(self.incident(incident_id="INC-REPLAY-1"))
        result = audit.replay(trace)
        self.assertTrue(result["identical"], result["differences"])
        self.assertFalse(result["model_changed"])

    def test_replay_uses_saved_trust_not_current_trust(self):
        trace = audit.decide(self.incident(incident_id="INC-REPLAY-2"))
        evidence.save_trust({**evidence.DEFAULT_TRUST, "infra_monitor": 0.3})  # trust changes later
        self.assertTrue(audit.replay(trace)["identical"])

    def test_replay_detects_edited_trace(self):
        trace = audit.decide(self.incident(incident_id="INC-REPLAY-3"))
        trace["confidence"] = 0.99
        result = audit.replay(trace)
        self.assertFalse(result["identical"])
        self.assertIn("confidence", [d["field"] for d in result["differences"]])
        self.assertIn("edited", result["note"])

    def test_replay_flags_changed_model_file(self):
        trace = audit.decide(self.incident(incident_id="INC-REPLAY-4"))
        with patch.object(audit, "_model_fingerprint", return_value="different000"):
            result = audit.replay(trace)
        self.assertTrue(result["model_changed"])

    def test_replay_reports_unusable_trace(self):
        result = audit.replay({"incident_id": "BROKEN", "input": {"cpu": 150}})
        self.assertFalse(result["identical"])
        self.assertTrue(result["error"])

    def test_saved_traces_can_all_be_replayed(self):
        audit.decide(self.incident(incident_id="INC-ALL-1"))
        audit.decide(self.incident(incident_id="INC-ALL-2", cpu=20, memory=40, error_rate=0.5,
                                   latency_ms=100, last_deploy_min=900))
        results = audit.replay_all()
        self.assertEqual(len(results), 2)
        self.assertTrue(all(r["identical"] for r in results))


if __name__ == "__main__":
    unittest.main(verbosity=2)
