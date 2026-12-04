"""Offline worker regression tests for advisory step verification."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import minimal_appworld_agent as runner


def action(code):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": "test-call", "type": "function", "function": {
            "name": "execute_python", "arguments": json.dumps({"code": code})}}]}


def verdict(decision="proceed", refs=(), advice=""):
    return {"role": "assistant", "content": json.dumps({
        "decision": decision, "reason": "Synthetic verdict",
        "evidence_ids": list(refs), "next_action": advice})}


class VerifierTests(unittest.TestCase):
    def run_worker(self, arm, responses, max_code_calls=1, recoveries=2):
        executed, requests = [], []
        responses = iter(responses)

        class World:
            task = types.SimpleNamespace(datetime="2023-08-03T14:00:00")

            def __init__(self, **kwargs):
                self.done = False

            def execute(self, code):
                executed.append(code)
                self.done = code == "good_action()"
                return "OK"

            def task_completed(self):
                return self.done

            def evaluate(self):
                return types.SimpleNamespace(to_dict=lambda: {"success": self.done})

            def close(self):
                pass

        class Client(runner.GatewayClient):
            def _complete(self, messages, tools, attempt):
                phase = attempt["phase"]
                requests.append((phase, tools, deepcopy(messages)))
                message = next(responses)
                finish = "tool_calls" if message.get("tool_calls") else "stop"
                return {"messages": messages}, {"model": "mock-model", "choices": [
                    {"message": message, "finish_reason": finish}]}

        world_task = World.task
        world_task.instruction = "test instructions"
        world_task.supervisor = {}
        world_task.app_descriptions = {}
        messages = [{"role": "system", "content": "actor instructions"},
                    {"role": "user", "content": "current task"}]
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            config = {"root": tmp, "environment_seed": 100, "max_code_calls": max_code_calls, "max_no_tool_recoveries": recoveries,
                      "code_timeout": 60, "max_observation_chars": 20000,
                      "logging": "lean", "alternatives_per_step": 0,
                      "verification_mode": "off" if arm == "off" else "on",
                      "task_checks": ["Historical check for a synthetic failure"] if arm == "history" else []}
            job = {"task_id": "test", "repetition": 1, "mode": "run", "experiment_name": "test",
                   "trial_directory": tmp, "gateway": {}, "config": config}
            (directory / "job.json").write_text(json.dumps(job))
            (directory / "manifest.json").write_text(json.dumps({
                "runner_revision": runner.RUNNER_REVISION, "config": config,
                "task_ids": ["test"], "jobs": [job],
            }))
            with patch.dict("sys.modules", {"appworld": types.SimpleNamespace(AppWorld=World)}), \
                 patch.object(runner, "GatewayClient", Client), \
                 patch.object(runner, "public_prompt", return_value=messages), \
                 patch.object(runner, "public_api_catalog", return_value={}), \
                 patch.object(runner, "api_trace_snapshot", return_value=[]), \
                 patch.object(runner, "api_trace_delta", return_value={"status": "available", "calls": []}), \
                 patch.object(runner, "db_export_manifest", return_value={}):
                runner.worker(directory / "job.json")
            result = json.loads((directory / "result.json").read_text())
            self.reviews = json.loads((directory / "verifications.json").read_text()) if (directory / "verifications.json").exists() else []
            self.turns = json.loads((directory / "model_turns.json").read_text()) if (directory / "model_turns.json").exists() else []
            if result["status"] == "graded":
                report = runner.export_report(directory)
                self.report = report
            return result, executed, requests

    def test_matched_requests_and_one_candidate_revision(self):
        off, off_code, off_requests = self.run_worker("off", [action("good_action()")])
        generic, generic_code, generic_requests = self.run_worker(
            "generic", [action("good_action()"), verdict()])
        history, history_code, history_requests = self.run_worker("history", [
            action("bad_action()"), verdict("revise", [-1], "Fix the action"),
            action("good_action()"), verdict()])
        self.assertTrue(all(result["task_success"] for result in (off, generic, history)))
        self.assertEqual(off_code, generic_code)
        self.assertEqual(history_code, ["good_action()"])
        self.assertEqual(history["verification_interventions"], 1)
        self.assertEqual(history["verification_calls"], 2)
        self.assertEqual(history["alternative_calls"], 0)
        self.assertEqual(off_requests[0], history_requests[0])
        self.assertEqual(generic_requests[0], history_requests[0])
        self.assertEqual([request[0] for request in history_requests],
                         ["final", "verifier", "revision", "verifier"])
        generic_payload = json.loads(generic_requests[1][2][-1]["content"])
        history_payload = json.loads(history_requests[1][2][-1]["content"])
        self.assertEqual(generic_payload["task_checks"], [])
        self.assertTrue(history_payload["task_checks"])
        self.assertEqual(history_payload["simulated_clock"], "2023-08-03T14:00:00")
        self.assertNotIn(history_payload["task_checks"][0], json.dumps(history_requests[2]))

    def test_invalid_reference_is_repaired_and_transport_errors_stay_ungraded(self):
        result, executed, requests = self.run_worker(
            "generic", [action("good_action()"), verdict(refs=[400]), verdict(refs=[-1])])
        self.assertTrue(result["task_success"])
        self.assertEqual(executed, ["good_action()"])
        self.assertIn("validation_error", requests[-1][2][-1]["content"])
        result, executed, _ = self.run_worker(
            "generic", [action("good_action()"), verdict(refs=[400]), verdict(refs=[401])])
        self.assertEqual(result["status"], "model_error")
        self.assertEqual(result["stop_reason"], "verification_error")
        self.assertIsNone(result["task_success"])
        self.assertFalse(executed)

    def test_reviewer_drops_old_exchanges_with_ids_preserved(self):
        c = runner.GatewayClient({}, {"context_size": 11000, "context_margin": 100})
        messages = [{"role": "system", "content": "rules"},
                    {"role": "user", "content": "task"},
                    action("lookup()"), {"role": "tool", "content": "X" * 8000},
                    action("read()"), {"role": "tool", "content": "recent observation"}]
        _, indices = runner.verifier_prompt(c, messages, action("finish()"))
        self.assertEqual(indices, {0, 1, 4, 5})
        self.assertEqual(len(messages), 6)

    def test_second_rejection_forwards_latest_candidate_and_records_disagreement(self):
        result, executed, requests = self.run_worker("generic", [
            action("original_action()"), verdict("revise", [-1], "Change the action"),
            action("good_action()"), verdict("revise", [-1], "Still disagree")])
        self.assertTrue(result["task_success"], result)
        self.assertEqual(result["stop_reason"], "task_completed")
        self.assertEqual(executed, ["good_action()"])
        self.assertEqual(result["verification_passthrough_steps"], 1)
        self.assertEqual(result["verification_approved_steps"], 0)
        self.assertEqual(result["verification_blocked_steps"], 0)
        self.assertEqual(result["revision_calls"], 1)
        self.assertEqual(result["verification_calls"], 2)
        self.assertEqual(self.reviews[-1]["status"], "passed_after_revision")
        self.assertEqual(self.reviews[-1]["forwarded_round"], 1)
        self.assertEqual(self.reviews[-1]["rounds"][-1]["verdict"]["decision"], "revise")
        self.assertTrue(self.turns[-1]["verification"]["passed_without_approval"])
        row = self.report["repetitions"][0]
        self.assertEqual(row["verification"]["verification_passthrough_steps"], 1)

    def test_gather_evidence_exhaustion_continues_to_next_decision(self):
        result, executed, _ = self.run_worker("generic", [
            action("original_action()"), verdict("gather_evidence", [], "Inspect state"),
            action("read_state()"), verdict("gather_evidence", [], "Inspect more"),
            action("good_action()"), verdict()], max_code_calls=2)
        self.assertTrue(result["task_success"], result)
        self.assertEqual(executed, ["read_state()", "good_action()"])
        self.assertEqual(result["code_calls"], 2)
        self.assertEqual(result["verification_passthrough_steps"], 1)
        self.assertEqual(result["verification_approved_steps"], 1)

    def test_passthrough_preserves_execution_budget(self):
        result, executed, _ = self.run_worker("generic", [
            action("original_action()"), verdict("revise", [-1], "Change"),
            action("read_state()"), verdict("revise", [-1], "Still disagree")])
        self.assertFalse(result["task_success"], result)
        self.assertEqual(result["stop_reason"], "max_code_calls")
        self.assertEqual(executed, ["read_state()"])
        self.assertEqual(result["code_calls"], 1)
        self.assertEqual(result["verification_passthrough_steps"], 1)

    def test_deterministically_invalid_candidate_still_uses_normal_validation(self):
        invalid = action("good_action()")
        invalid["tool_calls"][0]["function"]["name"] = "unavailable_tool"
        result, executed, requests = self.run_worker(
            "generic", [invalid, deepcopy(invalid)], recoveries=0)
        self.assertFalse(result["task_success"], result)
        self.assertEqual(executed, [])
        self.assertEqual(result["stop_reason"], "invalid_tool_call_recovery_exhausted")
        self.assertEqual(result["verification_passthrough_steps"], 1)
        self.assertEqual(result["code_calls"], 0)

if __name__ == "__main__":
    unittest.main()
