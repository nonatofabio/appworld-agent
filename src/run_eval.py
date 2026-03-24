"""
Minimal AppWorld agent — a target for auto-agent optimization.

This agent uses an LLM to generate Python code that calls AppWorld APIs
to complete tasks. It runs in a loop: generate code → execute → observe output → repeat.
"""

import os
import json
import sys
from appworld import AppWorld, load_task_ids

# The system prompt and agent logic live in agent.py (modifiable by auto-agent)
from agent import solve_task

EXPERIMENT_NAME = os.environ.get("EXPERIMENT_NAME", "auto-agent-run")
DATASET_NAME = os.environ.get("DATASET_NAME", "train")
MAX_TASKS = int(os.environ.get("MAX_TASKS", "0"))  # 0 = all


def main():
    task_ids = load_task_ids(DATASET_NAME)
    if MAX_TASKS > 0:
        task_ids = task_ids[:MAX_TASKS]

    results = []
    passed = 0

    for i, task_id in enumerate(task_ids):
        print(f"--- Task {i+1}/{len(task_ids)}: {task_id} ---", file=sys.stderr)

        with AppWorld(task_id=task_id, experiment_name=EXPERIMENT_NAME) as world:
            try:
                solve_task(world)
            except Exception as e:
                print(f"  Agent error: {e}", file=sys.stderr)

            ev = world.evaluate().to_dict()
            success = ev.get("success", False)
            if success:
                passed += 1

            results.append({
                "id": task_id,
                "success": success,
                "instruction": world.task.instruction[:200],
                "num_tests": ev.get("num_tests", 0),
                "passes": len(ev.get("passes", [])),
                "failures": len(ev.get("failures", [])),
                "failure_details": [
                    f.get("requirement", "") for f in ev.get("failures", [])
                ],
            })

            status = "✓" if success else "✗"
            print(f"  {status} {ev.get('passes', []).__len__()}/{ev.get('num_tests', 0)} tests", file=sys.stderr)

    accuracy = passed / len(task_ids) if task_ids else 0

    output = {
        "summary": {
            "accuracy": round(accuracy, 4),
            "total_cases": len(task_ids),
            "passed_cases": passed,
            "failed_cases": len(task_ids) - passed,
        },
        "cases": results,
    }

    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
