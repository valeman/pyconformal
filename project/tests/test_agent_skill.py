"""Validate the open-standard AI Agent Skill in skills/pyconformal/ so it stays
structurally sound and 100% in sync with pyconformal.__all__."""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import pyconformal as pc

REPO_ROOT = Path(__file__).resolve().parents[2]
SKILL_DIR = REPO_ROOT / "skills" / "pyconformal"
SKILL_MD = SKILL_DIR / "SKILL.md"


def test_skill_frontmatter_and_structure():
    assert SKILL_MD.is_file(), "skills/pyconformal/SKILL.md must exist"
    text = SKILL_MD.read_text(encoding="utf-8")
    m = re.match(r"^---\n(.*?)\n---\n", text, flags=re.S)
    assert m, "SKILL.md must start with YAML frontmatter"
    fm = m.group(1)
    assert re.search(r"^name:\s*pyconformal\s*$", fm, flags=re.M), "frontmatter must declare name: pyconformal"
    assert re.search(r"^description:\s*", fm, flags=re.M), "frontmatter must declare description"
    assert len(text.splitlines()) <= 260, "Keep SKILL.md concise for progressive disclosure"


def test_skill_relative_links_resolve():
    text = SKILL_MD.read_text(encoding="utf-8")
    links = re.findall(r"\]\((\./[^)]+)\)", text)
    assert links, "SKILL.md should link to progressive-disclosure reference files"
    for rel in links:
        target = (SKILL_DIR / rel).resolve()
        assert target.is_file(), f"Broken skill reference link: {rel}"
        assert target.stat().st_size > 200, f"Reference file is unexpectedly small: {rel}"


def test_skill_imports_and_full_estimator_coverage():
    files = [SKILL_MD, *sorted((SKILL_DIR / "references").glob("*.md"))]
    combined = "\n".join(p.read_text(encoding="utf-8") for p in files)

    # 1. Every symbol imported from pyconformal in code blocks must exist
    for m in re.finditer(r"from pyconformal import ([^\n#]+)", combined):
        for raw_name in m.group(1).split(","):
            sym = raw_name.strip().split(" as ")[0].strip()
            assert sym in pc.__all__, f"Skill imports unknown symbol from pyconformal: {sym!r}"

    # 2. Every public estimator / score class in pyconformal.__all__ (except *Result containers
    #    and CalibratedExplanation result object) must be referenced somewhere in the skill
    skip_containers = {"CalibratedExplanation"}
    missing = []
    for name in pc.__all__:
        if name.startswith("_") or name.endswith("Result") or name in skip_containers:
            continue
        obj = getattr(pc, name)
        if inspect.isclass(obj) and f"`{name}`" not in combined:
            missing.append(name)
    assert not missing, f"Public pyconformal classes missing from skills/pyconformal/: {missing}"
