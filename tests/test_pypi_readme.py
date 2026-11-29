"""The README as PyPI shows it: every relative link and image points at this version's tag."""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
HOOK = PYPROJECT["tool"]["hatch"]["metadata"]["hooks"]["fancy-pypi-readme"]
TAG = f"v{PYPROJECT['project']['version']}"


def pypi_readme() -> str:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    for rule in HOOK["substitutions"]:
        text = re.sub(rule["pattern"], rule["replacement"], text)
    return text


def test_the_substitutions_name_this_versions_tag() -> None:
    for rule in HOOK["substitutions"]:
        assert f"/{TAG}/" in rule["replacement"], rule["replacement"]


def test_no_relative_link_or_image_is_left() -> None:
    targets = re.findall(r"\]\(([^)\s]+)\)", pypi_readme())
    assert targets
    relative = [t for t in targets if not t.startswith(("https://", "http://", "#", "mailto:"))]
    assert relative == []


def test_each_rewritten_link_names_a_file_in_the_checkout() -> None:
    prefixes = (
        f"https://raw.githubusercontent.com/CRSiegfried/ommat/{TAG}/",
        f"https://github.com/CRSiegfried/ommat/blob/{TAG}/",
    )
    rewritten = [t for t in re.findall(r"\]\(([^)\s]+)\)", pypi_readme()) if t.startswith(prefixes)]
    assert rewritten
    for target in rewritten:
        path = target
        for prefix in prefixes:
            path = path.removeprefix(prefix)
        assert (ROOT / path.partition("#")[0]).is_file(), target


def test_an_image_points_at_the_raw_file() -> None:
    images = re.findall(r"!\[[^\]]*\]\(([^)\s]+)\)", pypi_readme())
    assert images
    for image in images:
        assert not image.startswith("https://github.com/CRSiegfried/ommat/blob/"), image
