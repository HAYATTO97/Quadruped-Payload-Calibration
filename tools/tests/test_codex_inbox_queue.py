import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    "queue_watch", Path(__file__).resolve().parents[1] / "codex_inbox_queue.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class QueueTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.state = self.root / ".agents/codex_queue"
        (self.root / ".agents/to_codex").mkdir(parents=True)
        (self.root / ".agents/to_codex" / module.BASELINE).touch()
        for item in (patch.object(module, "ROOT", self.root),
                     patch.object(module, "STATE_DIR", self.state)):
            item.start()
            self.addCleanup(item.stop)

    def run_args(self, *args):
        with patch("sys.argv", ["queue", *args]):
            module.main()

    def read(self):
        return json.loads((self.state / "state.json").read_text())

    def test_queue_once_ack_then_queue(self):
        with patch.object(module.subprocess, "run") as run:
            run.return_value.stdout = "Queued message test for thread test."
            self.run_args("--tick")
            self.run_args("--tick")
            self.assertEqual(run.call_count, 1)
            self.assertIn("queue", run.call_args.args[0])
            self.assertNotIn("exec", run.call_args.args[0])
            tick = self.read()["pending"]["id"]
            self.run_args("--ack", tick, "--cursor", module.BASELINE)
            self.assertIsNone(self.read()["pending"])
            self.run_args("--tick")
            self.assertEqual(run.call_count, 2)

    def test_failure_does_not_resend_or_advance(self):
        with patch.object(module.subprocess, "run", side_effect=RuntimeError("transport")) as run:
            with self.assertRaises(SystemExit):
                self.run_args("--tick")
            self.run_args("--tick")
            self.assertEqual(run.call_count, 1)
        self.assertEqual(self.read()["phase"], "delivery_uncertain")
        self.assertEqual(self.read()["cursor"], module.BASELINE)

    def test_invalid_ack(self):
        state = {"pending": {"id": "ok"}, "cursor": module.BASELINE}
        for tick, cursor in [("bad", module.BASELINE), ("ok", "README.md"),
                             ("ok", "20260901_000000_claude_to_codex_old.md")]:
            with self.assertRaises(ValueError):
                module.acknowledge(state, tick, cursor)
        self.assertEqual(state["pending"]["id"], "ok")

    def test_status_does_not_create_state(self):
        self.run_args("--status")
        self.assertFalse(self.state.exists())


if __name__ == "__main__":
    unittest.main()
