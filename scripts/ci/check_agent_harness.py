#!/usr/bin/env python3
"""Check harness navigation and keep local run records out of version control."""

from pathlib import Path
import re
import subprocess
import sys


LINK = re.compile(r"\[[^\]\n]+\]\(([^)\n]+)\)")
LITERAL = re.compile(r"`([^`\n]+)`")
LOCAL_RECORDS = (".agents/workspace/", ".agents/history/")


def check_harness(root: Path) -> list[str]:
    root = root.resolve()
    errors = []
    required = ["AGENTS.md", "CLAUDE.md", ".agents/README.md",
                ".agents/shared/run.md", ".agents/shared/delegation.md"]
    for name in required:
        if not (root / name).is_file():
            errors.append(f"missing harness entry: {name}")
    if errors:
        return errors

    def read(path):
        return path.read_text(encoding="utf-8")

    def git(*args):
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)

    roles = sorted((root / ".agents/agents").glob("*.md"))
    skills = sorted((root / ".agents/skills").glob("*/SKILL.md"))
    prompts = sorted((root / ".agents/prompts").glob("*.md"))
    shared = sorted((root / ".agents/shared").glob("*.md"))
    for label, paths in (("roles", roles), ("skills", skills), ("prompts", prompts)):
        if not paths:
            errors.append(f"no {label} found in harness")
    docs = sorted(set([root / name for name in required] + roles + skills + prompts + shared))

    if not re.search(r"^@AGENTS\.md\s*$", read(root / "CLAUDE.md"), re.M):
        errors.append("CLAUDE.md: missing @AGENTS.md import")

    # All entrypoints must be discoverable without runtime-specific registration.
    index = root / ".agents/README.md"
    indexed = {(index.parent / target.split("#")[0]).resolve()
               for target in LINK.findall(read(index)) if "://" not in target}
    for path in roles + skills + prompts:
        if path.resolve() not in indexed:
            errors.append(f"{path.relative_to(root)}: not indexed in .agents/README.md")

    for path in roles + skills:
        text = read(path)
        parts = text.split("---", 2)
        metadata = parts[1] if text.startswith("---\n") and len(parts) == 3 else ""
        expected = path.parent.name if path.name == "SKILL.md" else path.stem
        name = re.search(r"^name:\s*([a-z0-9-]+)\s*$", metadata, re.M)
        if not name or name.group(1) != expected:
            errors.append(f"{path.relative_to(root)}: metadata name must be {expected}")
        if not re.search(r"^description:[ \t]*\S[^\n]*$", metadata, re.M):
            errors.append(f"{path.relative_to(root)}: missing description")

    for path in prompts:
        text = read(path)
        for name in (".agents/shared/run.md", ".agents/shared/delegation.md"):
            if name not in text:
                errors.append(f"{path.relative_to(root)}: missing shared contract {name}")
        if not re.search(r"\.agents/workspace/[a-z-]+-<slug>-<yyyymmdd>/", text):
            errors.append(f"{path.relative_to(root)}: missing unique run directory template")

    for path in docs:
        text = read(path)
        references = [(target.split("#")[0], path.parent)
                      for target in LINK.findall(text)
                      if "://" not in target and not target.startswith(("#", "mailto:"))]
        for token in LITERAL.findall(text):
            if token.startswith(".agents/") and not any(c in token for c in "<>* "):
                if not token.startswith(LOCAL_RECORDS):
                    references.append((token, root))
        for target, base in references:
            resolved = (base / target).resolve()
            if not resolved.is_relative_to(root):
                errors.append(f"{path.relative_to(root)}: nonportable local link {target}")
            elif not resolved.exists():
                errors.append(f"{path.relative_to(root)}: missing reference {target}")

        relative = str(path.relative_to(root))
        ignored = git("check-ignore", "--no-index", "-q", "--", relative)
        if ignored.returncode == 0:
            errors.append(f"ignored harness file: {relative}")
        elif ignored.returncode != 1:
            errors.append(f"cannot check ignore status of {relative}: {ignored.stderr.strip()}")

    for directory in LOCAL_RECORDS:
        probe = directory + "ignore-probe/record.md"
        ignored = git("check-ignore", "--no-index", "-q", "--", probe)
        if ignored.returncode != 0:
            errors.append(f"local records not ignored: {directory}; {ignored.stderr.strip()}")
    tracked = git("ls-files", "-z", "--", *LOCAL_RECORDS)
    if tracked.returncode:
        errors.append(f"cannot check tracked local records: {tracked.stderr.strip()}")
    elif tracked.stdout:
        errors.append("tracked local records: " + ", ".join(tracked.stdout.rstrip("\0").split("\0")))
    return errors


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    try:
        errors = check_harness(root)
    except (OSError, UnicodeError) as error:
        errors = [f"harness check could not run: {error}"]
    if errors:
        print("Agent harness check failed:", file=sys.stderr)
        for error in errors:
            print(f"  {error}", file=sys.stderr)
        return 1
    print("Agent harness navigation and local-record boundaries passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
