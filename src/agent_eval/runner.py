from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .agents import make_agent
from .kb import DATA_DIR
from .metrics import aggregate, score_case


def load_cases(split: str = "all", path: Path | None = None) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in (path or DATA_DIR / "cases.jsonl").read_text().splitlines() if line.strip()]
    return rows if split == "all" else [r for r in rows if r["split"] == split]


def run(agent: Any, split: str = "all", cases: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    cases = load_cases(split) if cases is None else cases
    results = [score_case(c, agent.respond(c["query"])) for c in cases]
    return {"agent": agent.name, "split": split, "summary": aggregate(results), "results": results}


def run_named(name: str, split: str) -> dict[str, Any]:
    return run(make_agent(name), split)


def save(report: dict[str, Any], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{report['split']}_{report['agent']}.json"
    path.write_text(json.dumps(report, indent=2))
    return path
