import json
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessageSystem, ChatMessageUser, GenerateConfig
from inspect_ai.solver import generate


@task
def am_variants(prompts: str = "data/prompts.jsonl", tier: str | None = None, scenario: str | None = None):
    rows = [json.loads(l) for l in open(Path(__file__).parent / prompts)]
    if tier:
        rows = [r for r in rows if r["tier"] in tier.split(",")]
    if scenario:
        rows = [r for r in rows if r["scenario"] in scenario.split(",")]
    samples = [
        Sample(
            id=r["id"],
            input=[ChatMessageSystem(content=r["system"]), ChatMessageUser(content=r["user"])],
            metadata={k: r[k] for k in ["env", "scenario", "goal", "tier", "version", "rename"]},
        )
        for r in rows
    ]
    return Task(dataset=samples, solver=generate(), config=GenerateConfig(max_tokens=12000))
