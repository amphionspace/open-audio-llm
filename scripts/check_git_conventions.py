"""Check branch and commit naming (the user's branch and commit naming rule).

Usage: check_git_conventions.py --branch <name> --range <base>..<head>
Exits 1 and lists every violation; CI runs it on pull requests.
"""
import argparse
import re
import subprocess
import sys

BRANCH = re.compile(r"^(feat|fix|chore|docs|refactor|test|ci|perf)/[a-z0-9]+(?:[.-][a-z0-9]+)*$")
# Conventional Commit subject: type, optional scope, optional "!", then a description.
SUBJECT = re.compile(r"^(feat|fix|chore|docs|refactor|test|ci|perf|build|style|revert)(\([\w.-]+\))?!?: \S")
# Tool or runtime branding; 33 of the 300 commits before this check carried a Claude co-author trailer.
BRANDING = re.compile(r"\b(claude|codex|anthropic|openai|chatgpt|copilot)\b", re.IGNORECASE)


def branch_errors(name):
    errors = []
    if not BRANCH.match(name):
        errors.append(f"branch {name!r}: use <feat|fix|chore|docs|refactor|test|ci|perf>/lowercase-kebab-case")
    if BRANDING.search(name):
        errors.append(f"branch {name!r}: contains tool branding")
    return errors


def commit_errors(sha, message):
    subject = message.splitlines()[0] if message else ""
    errors = []
    # Merge commits are written by the hosting service.
    if not subject.startswith("Merge ") and not SUBJECT.match(subject):
        errors.append(f"{sha[:7]} {subject!r}: subject is not a Conventional Commit")
    if BRANDING.search(message):
        errors.append(f"{sha[:7]} {subject!r}: message contains tool branding (e.g. a Co-Authored-By trailer)")
    return errors


def commits(revision_range):
    output = subprocess.run(["git", "log", "--format=%H%x00%B%x01", revision_range],
                            capture_output=True, text=True, check=True).stdout
    for record in output.split("\x01"):
        if record.strip():
            sha, message = record.strip("\n").split("\x00", 1)
            yield sha, message.strip()


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--branch")
    parser.add_argument("--range", dest="revision_range")
    args = parser.parse_args(argv)
    errors = branch_errors(args.branch) if args.branch else []
    if args.revision_range:
        for sha, message in commits(args.revision_range):
            errors += commit_errors(sha, message)
    for error in errors:
        print(error, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
