"""
Minimal AppWorld agent — a target for auto-agent optimization.

This agent uses an LLM to generate Python code that calls AppWorld APIs
to complete tasks. It runs in a loop: generate code → execute → observe output → repeat.
"""

import os
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from appworld import AppWorld, load_task_ids

EXPERIMENT_NAME = os.environ.get("EXPERIMENT_NAME", "auto-agent-run")
DATASET_NAME = os.environ.get("DATASET_NAME", "train")
MAX_TASKS = int(os.environ.get("MAX_TASKS", "0"))  # 0 = all
CONCURRENCY = int(os.environ.get("EVAL_CONCURRENCY", "1"))


def run_single_task(task_id, experiment_name, index, total):
    """Run a single task in its own process (avoids freezegun conflicts)."""
    from agent import solve_task

    print(f"--- Task {index}/{total}: {task_id} ---", file=sys.stderr)

    with AppWorld(task_id=task_id, experiment_name=experiment_name) as world:
        try:
            solve_task(world)
        except Exception as e:
            print(f"  Agent error: {e}", file=sys.stderr)

        ev = world.evaluate().to_dict()
        success = ev.get("success", False)

        status = "✓" if success else "✗"
        print(f"  {status} {len(ev.get('passes', []))}/{ev.get('num_tests', 0)} tests — {task_id}", file=sys.stderr)

        return {
            "id": task_id,
            "success": success,
            "instruction": world.task.instruction[:200],
            "num_tests": ev.get("num_tests", 0),
            "passes": len(ev.get("passes", [])),
            "failures": len(ev.get("failures", [])),
            "failure_details": [
                f.get("requirement", "") for f in ev.get("failures", [])
            ],
        }


def main():
    task_ids = load_task_ids(DATASET_NAME)
    if MAX_TASKS > 0:
        task_ids = task_ids[:MAX_TASKS]

    total = len(task_ids)
    results = []
    passed = 0

    if CONCURRENCY <= 1:
        # Sequential — original behavior
        for i, task_id in enumerate(task_ids):
            result = run_single_task(task_id, EXPERIMENT_NAME, i + 1, total)
            results.append(result)
            if result["success"]:
                passed += 1
    else:
        # Parallel — each task in its own process
        print(f"Running {total} tasks with concurrency={CONCURRENCY}", file=sys.stderr)
        futures = {}
        with ProcessPoolExecutor(max_workers=CONCURRENCY) as pool:
            for i, task_id in enumerate(task_ids):
                # Each parallel task gets a unique experiment name to avoid conflicts
                exp_name = f"{EXPERIMENT_NAME}-{task_id}"
                f = pool.submit(run_single_task, task_id, exp_name, i + 1, total)
                futures[f] = task_id

            for f in as_completed(futures):
                try:
                    result = f.result()
                    results.append(result)
                    if result["success"]:
                        passed += 1
                except Exception as e:
                    task_id = futures[f]
                    print(f"  Task {task_id} crashed: {e}", file=sys.stderr)
                    results.append({
                        "id": task_id, "success": False,
                        "instruction": "", "num_tests": 0,
                        "passes": 0, "failures": 0,
                        "failure_details": [str(e)],
                    })

    accuracy = passed / total if total else 0

    output = {
        "summary": {
            "accuracy": round(accuracy, 4),
            "total_cases": total,
            "passed_cases": passed,
            "failed_cases": total - passed,
        },
        "cases": sorted(results, key=lambda r: r["id"]),
    }

    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
