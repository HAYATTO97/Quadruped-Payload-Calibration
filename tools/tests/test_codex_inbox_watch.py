import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location(
    "codex_watch", Path(__file__).resolve().parents[1] / "codex_inbox_watch.py")
watch = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(watch)


class WatchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for directory in (".agents/to_codex", ".agents/to_claude", "worklog"):
            (self.root / directory).mkdir(parents=True)
        self.state = self.root / ".agents/codex_watch"
        self.name = "20260908_140000_claude_to_codex_new.md"
        self.patches = [patch.object(watch, "ROOT", self.root),
                        patch.object(watch, "STATE", self.state),
                        patch("sys.argv", ["watch"])]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)

    def message(self):
        (self.root / ".agents/to_codex" / self.name).write_text("new evidence")

    def state_data(self):
        return json.loads((self.state / "state.json").read_text())

    def fake_model(self, needs_reply):
        def run(command, **kwargs):
            self.assertIn("read-only", command)
            self.assertIn('approval_policy="never"', command)
            self.assertEqual(kwargs["timeout"], 840)
            out = Path(command[command.index("--output-last-message") + 1])
            out.write_text(json.dumps({"needs_reply": needs_reply,
                                      "body": "Evidence inspected; hardware validation remains pending."}))
        return run

    def test_no_new_message_uses_no_model(self):
        (self.root / ".agents/to_codex/README.md").touch()
        (self.root / ".agents/to_codex" / watch.BASELINE).touch()
        with patch.object(watch.subprocess, "run") as run:
            watch.main()
            run.assert_not_called()

    def test_reply_and_no_duplicate(self):
        self.message()
        with patch.object(watch.subprocess, "run", side_effect=self.fake_model(True)) as run:
            watch.main()
            watch.main()
            self.assertEqual(run.call_count, 1)
        replies = list((self.root / ".agents/to_claude").iterdir())
        self.assertEqual(len(replies), 1)
        self.assertIn(self.name, replies[0].read_text())
        self.assertEqual(self.state_data()["cursor"], self.name)

    def test_ack_does_not_send_reply(self):
        self.message()
        with patch.object(watch.subprocess, "run", side_effect=self.fake_model(False)):
            watch.main()
        self.assertEqual(list((self.root / ".agents/to_claude").iterdir()), [])
        self.assertEqual(self.state_data()["last_outcome"], "ack_only")

    def test_failure_preserves_cursor(self):
        self.message()
        with patch.object(watch.subprocess, "run", side_effect=RuntimeError("failure")):
            with self.assertRaises(SystemExit):
                watch.main()
        self.assertEqual(self.state_data()["cursor"], watch.BASELINE)

    def test_result_validation(self):
        for value in ({"body": "missing"}, {"needs_reply": "true", "body": "bad"},
                      {"needs_reply": True, "body": ""}):
            with self.assertRaises(ValueError):
                watch.validate_result(value)


if __name__ == "__main__":
    unittest.main()
