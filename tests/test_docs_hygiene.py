"""Docs hygiene — the lints that replaced agent-facing prose (2026-12-11 audit).

Plans and run logs live in git history and the issue tracker, not in the tree;
generated artefacts stay untracked; surviving docs stay linked, resolvable, and in
sync with the configs they quote. CI runs this file; it is the "CI check blocking
new tracked plan/archive folders".
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

PLAN_PATTERNS = (
    r"(^|/)todo\.md$",
    r"(^|/)(plans?|NOTES)\.md$",
    r"(^|/)(archive|archives|attic)/",
    r"run[-_]log",
    r"agent_digest",
)
GENERATED_ARTEFACTS = (
    "configs/domains/clash_royale/cards.json",  # tools/build_card_db.py owns it
    "ledger/STRATEGY_LEDGER.md",  # `droid-harness ledger` regenerates it
)


def tracked() -> list[Path]:
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout
    return [ROOT / line for line in out.splitlines() if line]


def test_no_tracked_plan_or_archive_files():
    offenders = [p.relative_to(ROOT).as_posix() for p in tracked()
                 if any(re.search(pat, p.relative_to(ROOT).as_posix()) for pat in PLAN_PATTERNS)]
    assert offenders == [], "plan/run-log files belong in git history and issues, not the tree"


def test_generated_artifacts_are_not_tracked():
    names = {p.relative_to(ROOT).as_posix() for p in tracked()}
    assert not (names & set(GENERATED_ARTEFACTS)), "regenerable artefacts must stay untracked"


def test_retired_files_are_not_referenced():
    retired = ("todo.md", "ledger/STRATEGY_LEDGER.md")
    for p in tracked():
        if p.suffix not in {".md", ".yaml", ".yml", ".toml", ".cfg"}:
            continue
        text = p.read_text(errors="replace")
        for r in retired:
            assert r not in text, f"{p.relative_to(ROOT).as_posix()} references retired {r}"


def test_markdown_relative_links_resolve():
    for p in tracked():
        if p.suffix != ".md":
            continue
        text = p.read_text(errors="replace")
        for m in re.finditer(r"\]\(([^)#\s]+)(#[^)]*)?\)", text):
            target = m.group(1)
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            assert (p.parent / target).exists(), f"{p.name}: broken relative link {target}"


def test_every_doc_is_linked_from_the_readme():
    readme = (ROOT / "README.md").read_text()
    docs = sorted((ROOT / "docs").glob("*.md"))
    assert docs, "docs/ vanished without README becoming the whole document"
    for d in docs:
        assert f"docs/{d.name}" in readme, f"orphan doc: docs/{d.name} is not linked from README.md"


def cli_commands() -> set[str]:
    """The commands argparse actually exposes (loop-registered names included)."""
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    r = subprocess.run([sys.executable, "-m", "droid_harness.cli", "--help"],
                       cwd=ROOT, capture_output=True, text=True, env=env)
    joined = " ".join(r.stdout.split())
    blocks = re.findall(r"\{([a-z0-9,-]+)\}", joined)
    best = max(blocks, key=len) if blocks else ""
    return set(best.split(","))


def test_readme_commands_exist_in_cli():
    readme = (ROOT / "README.md").read_text()
    named = set(re.findall(r"`droid-harness ([a-z][a-z0-9-]+)", readme))
    assert named, "README no longer names any droid-harness command"
    missing = named - cli_commands()
    assert not missing, f"README names commands cli.py does not define: {sorted(missing)}"


def test_champion_names_a_loadable_strategy():
    champ = (ROOT / "configs/strategies/CHAMPION").read_text().strip()
    path = ROOT / "configs/strategies" / champ
    assert path.exists(), f"CHAMPION names a missing file: {champ}"
    from droid_harness.domains.clash_royale.policy.strategy import load_strategy

    spec, params, sid = load_strategy(path)
    assert len(params.deck) == 8
    assert len(sid) == 12


def test_new_phone_reference_values_match_configs():
    """docs/new-phone.md quotes calibration values; the quotes must track the configs."""
    doc = (ROOT / "docs/new-phone.md").read_text()
    prof = yaml.safe_load((ROOT / "configs/device_profiles/phone-a.yaml").read_text())
    assert f"exec_latency_ms: {prof['exec_latency_ms']}" in doc
    assert f"scrcpy-server-v{prof['scrcpy_server_version']}" in doc

    arena = yaml.safe_load((ROOT / "configs/domains/clash_royale/arena/phone-a.yaml").read_text())
    ry, bx = arena["river_y"], arena["bridges_x"]
    assert f"river y {ry[0]}–{ry[1]}" in doc, "new-phone.md river_y is stale"
    assert f"{bx[0]} / {bx[1]}" in doc, "new-phone.md bridges_x is stale"

    rois = yaml.safe_load((ROOT / "configs/domains/clash_royale/rois/phone-a.yaml").read_text())
    lo, hi = rois["elixir_hsv_lo"], rois["elixir_hsv_hi"]
    assert f"[{lo[0]},{lo[1]},{lo[2]}]–[{hi[0]},{hi[1]},{hi[2]}]" in doc, "new-phone.md HSV is stale"

    screens = {p.stem.split("__")[0]
               for p in (ROOT / "configs/domains/clash_royale/screens/phone-a").iterdir()}
    expected = ("HOME", "MENU", "TRAINING_CONFIRM", "LOADING", "MATCHMAKING", "TROPHY_ROAD",
                "IN_BATTLE", "RESULT_WIN", "RESULT_LOSS")
    missing = [n for n in expected if n not in screens]
    assert not missing, f"new-phone.md names screens that are not captured: {missing}"
