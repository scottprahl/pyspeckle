"""Verify that a release tag and version metadata agree."""

import argparse
import ast
import re
from pathlib import Path


def _match(pattern, content, label):
    """Return one metadata field, or explain why it cannot be checked."""
    match = re.search(pattern, content, flags=re.MULTILINE)
    if match is None:
        raise ValueError(f"{label} is missing or still marked unreleased")
    return match.group(1)


def check_release(tag=None):
    """Check the version fields that will be frozen in the release tag."""
    source = ast.parse(Path("pyspeckle/__init__.py").read_text(encoding="utf-8"))
    version = next(
        ast.literal_eval(node.value)
        for node in source.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "__version__" for target in node.targets)
    )
    citation = Path("CITATION.cff").read_text(encoding="utf-8")
    readme = Path("README.rst").read_text(encoding="utf-8")
    changelog = Path("CHANGELOG.rst").read_text(encoding="utf-8")

    cited_version = _match(r"^version:\s*['\"]?([^\s'\"]+)", citation, "CITATION.cff version")
    preferred_version = _match(r"^  version:\s*['\"]?([^\s'\"]+)", citation, "preferred-citation version")
    readme_version = _match(r"\(Version ([^)]+)\)", readme, "README citation version")
    bibtex_version = _match(r"^\s+version\s*=\s*\{([^}]+)\}", readme, "README BibTeX version")
    if any(value != version for value in (cited_version, preferred_version, readme_version, bibtex_version)):
        raise ValueError(f"citation and README versions must all match package version {version}")

    # the first heading underlined with dashes is the newest release, and must be dated
    newest = _match(r"^(\S.*)\n-{3,}$", changelog, "CHANGELOG.rst section")
    changelog_version = _match(r"^(\S+) \(\d{1,2} [A-Z][a-z]+ \d{4}\)$", newest, "date of newest CHANGELOG.rst section")
    if changelog_version != version:
        raise ValueError(f"newest CHANGELOG.rst section {changelog_version} must match package version {version}")

    if tag is not None and tag != version:
        raise ValueError(f"release tag {tag!r} must match package version {version!r}")
    print(f"Release versions match {version}.")


def main():
    """Parse an optional published tag and report validation failures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", help="published GitHub release tag")
    args = parser.parse_args()
    try:
        check_release(args.tag)
    except (ValueError, StopIteration) as exc:
        parser.exit(1, f"Release check failed: {exc}\n")


if __name__ == "__main__":
    main()
