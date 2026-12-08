import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "check_git_conventions", Path(__file__).parents[1] / "scripts/check_git_conventions.py")
conventions = importlib.util.module_from_spec(spec)
spec.loader.exec_module(conventions)


@pytest.mark.parametrize("name", ["feat/session-linking-v2", "chore/prune-agent-docs", "fix/tsasr-0.3"])
def test_conventional_branches_pass(name):
    assert conventions.branch_errors(name) == []


@pytest.mark.parametrize("name", ["main-fix", "Feat/x", "feat/Upper", "feature/x", "fix/claude-holder",
                                  "chore/codex-cleanup"])
def test_unconventional_or_branded_branches_fail(name):
    assert conventions.branch_errors(name)


def test_branded_trailer_fails_even_with_a_good_subject():
    message = "fix: skip a holder round\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
    assert conventions.commit_errors("0" * 40, message)


@pytest.mark.parametrize("message", ["fix(tsasr): align audio preprocessing", "docs: record results",
                                     "Merge pull request #52 from amphionspace/feat/x"])
def test_conventional_subjects_pass(message):
    assert conventions.commit_errors("0" * 40, message) == []


@pytest.mark.parametrize("message", ["Fix stuff", "update", "fix:missing space"])
def test_unconventional_subjects_fail(message):
    assert conventions.commit_errors("0" * 40, message)
