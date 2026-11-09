"""Regression checks for discoverability and local-record isolation."""

import importlib.util
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[3]
CHECKER = ROOT / "scripts/ci/check_agent_harness.py"


class AgentHarnessTest(unittest.TestCase):
    def setUp(self):
        self.assertTrue(CHECKER.is_file(), "The harness consistency checker is missing")
        spec = importlib.util.spec_from_file_location("agent_harness", CHECKER)
        self.checker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.checker)
        scratch = ROOT / ".agents/workspace"
        scratch.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=scratch, prefix="harness-check-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        self.write(".gitignore", ".agents/workspace/\n.agents/history/\n")
        self.write("AGENTS.md", "# Rules\n[Harness](.agents/README.md)\n")
        self.write("CLAUDE.md", "# Rules\n\n@AGENTS.md\n")
        self.write(".agents/shared/run.md", "# Run lifecycle\n")
        self.write(".agents/shared/delegation.md", "# Delegation\n")
        self.write(".agents/README.md", "[Role](agents/scout.md)\n"
                   "[Skill](skills/verify/SKILL.md)\n[Workflow](prompts/dev.md)\n")
        self.write(".agents/agents/scout.md", "---\nname: scout\n"
                   "description: Locate source.\n---\n# Scout\n")
        self.write(".agents/skills/verify/SKILL.md", "---\nname: verify\n"
                   "description: Use when verifying a patch.\n---\n# Verify\n")
        self.write(".agents/prompts/dev.md", "# Development\n"
                   "Read `.agents/shared/run.md` and `.agents/shared/delegation.md`.\n"
                   "Use `.agents/workspace/dev-<slug>-<yyyymmdd>/`.\n")

    def write(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def errors(self):
        return self.checker.check_harness(self.root)

    def test_discoverable_harness_and_ignored_records_are_valid(self):
        self.assertEqual(self.errors(), [])

    def test_missing_local_link_blocks_reader_navigation(self):
        self.write(".agents/agents/scout.md", "[Missing](../skills/missing/SKILL.md)\n")
        self.assertTrue(any("missing/SKILL.md" in e for e in self.errors()))

    def test_missing_backtick_reference_is_not_silently_ignored(self):
        self.write(".agents/shared/run.md", "Read `.agents/shared/absent.md`.\n")
        self.assertTrue(any("absent.md" in e for e in self.errors()))

    def test_blanket_ignore_hides_reusable_harness(self):
        self.write(".gitignore", ".agents/\n")
        self.assertTrue(any("ignored harness" in e for e in self.errors()))

    def test_unignored_history_could_leak_local_records(self):
        self.write(".gitignore", ".agents/workspace/\n")
        self.assertTrue(any("history" in e and "not ignored" in e for e in self.errors()))

    def test_force_added_records_fail_even_with_ignore_rule(self):
        self.write(".agents/history/recovery.txt", "Unique local recovery data\n")
        subprocess.run(["git", "add", "-f", ".agents/history/recovery.txt"],
                       cwd=self.root, check=True)
        self.assertTrue(any("tracked local records" in e for e in self.errors()))

    def test_unindexed_role_is_not_discoverable(self):
        self.write(".agents/agents/unused.md", "---\nname: unused\n"
                   "description: Unlinked role.\n---\n")
        self.assertTrue(any("not indexed" in e and "unused.md" in e for e in self.errors()))

    def test_wrong_skill_identity_breaks_selection(self):
        self.write(".agents/skills/verify/SKILL.md", "---\nname: another-skill\n"
                   "description: Use when verifying.\n---\n")
        self.assertTrue(any("name" in e and "verify" in e for e in self.errors()))

    def test_workflow_without_shared_lifecycle_is_incomplete(self):
        self.write(".agents/prompts/dev.md", "# Development\n")
        self.assertTrue(any("shared/run.md" in e for e in self.errors()))

    def test_missing_claude_import_loses_shared_rules(self):
        self.write("CLAUDE.md", "# Rules\n")
        self.assertTrue(any("@AGENTS.md" in e for e in self.errors()))


if __name__ == "__main__":
    unittest.main()
