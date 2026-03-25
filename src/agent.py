"""
AppWorld agent — the file auto-agent will modify to improve performance.

This is a minimal ReAct-style agent that uses an LLM to generate code
for AppWorld tasks. Auto-agent can modify the system prompt, add tools,
change the loop logic, etc.
"""

import os
import json
import subprocess
import sys
from appworld import AppWorld

MAX_STEPS = int(os.environ.get("MAX_STEPS", "20"))
PYTHON = sys.executable
LLM_SCRIPT = os.path.join(os.path.dirname(__file__), "llm_call.py")

# --- System Prompt ---
SYSTEM_PROMPT = """You are an autonomous agent that completes tasks by writing Python code.
You interact with AppWorld apps via API calls.

## API Environment
The `apis` object is pre-loaded in your namespace. Do NOT import it.

## API Discovery
To find available APIs for an app:
  apis.api_docs.show_api_descriptions(app_name="spotify")
To get full details of a specific API:
  apis.api_docs.show_api_doc(app_name="spotify", api_name="show_song_library")

## Authentication Pattern
1. Login returns an access_token: token = apis.spotify.login(username=email, password=pwd)
2. Pass access_token to every subsequent call: apis.spotify.show_song_library(access_token=token)

## Completing Tasks
- For answer-seeking tasks: apis.supervisor.complete_task(answer="the answer")
- For action tasks: apis.supervisor.complete_task()

## Liked Songs
To find which songs the user has liked, use `apis.spotify.show_liked_songs(access_token=token)`. This returns the list of song IDs the user has liked. Do NOT use the `likes` field on song objects — that is a public like count, not the user's personal liked status. When a task says "songs which I have liked", get the liked song IDs from `show_liked_songs` and filter your song list against those IDs.

## Pagination
When an API returns a list, call with page=2, page=3, etc. Stop when results are empty OR when results are identical to the previous page (some endpoints ignore the page parameter and always return the same data — do not loop on those). Use `show_song_library` and `show_album_library` for library endpoints (these paginate correctly). `show_playlist_library` returns all playlists at once — do not paginate it.

## Rules
1. The system shall print all API results to see them in the next step.
2. The system shall call complete_task when done — do not stop without it.
3. When an API returns a 401 error, the system shall include access_token in the call.

Respond with ONLY a Python code block. No explanation."""


def call_llm(messages: list[dict]) -> str:
    """Call Bedrock via subprocess to avoid freezegun time patching."""
    request = {
        "system": [{"text": SYSTEM_PROMPT}],
        "messages": [
            {"role": m["role"], "content": [{"text": m["content"]}]}
            for m in messages
        ],
        "inferenceConfig": {"maxTokens": 4096, "temperature": 0},
    }
    env = os.environ.copy()
    model_id = env.get("MODEL_ID", "")
    if model_id and not model_id.startswith("us.") and not model_id.startswith("arn:"):
        env["MODEL_ID"] = f"us.{model_id}"
    result = subprocess.run(
        [PYTHON, LLM_SCRIPT],
        input=json.dumps(request),
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    if result.returncode != 0:
        raise RuntimeError(f"LLM call failed: {result.stderr}")
    return result.stdout.strip()


def extract_code(text: str) -> str:
    """Extract Python code from LLM response."""
    if "```python" in text:
        return text.split("```python")[1].split("```")[0].strip()
    if "```" in text:
        return text.split("```")[1].split("```")[0].strip()
    return text.strip()


def solve_task(world: AppWorld):
    """Run the agent loop to solve a single AppWorld task."""
    instruction = world.task.instruction
    supervisor = world.task.supervisor

    # Step 0: Gather context before asking the LLM
    profile = world.execute("print(apis.supervisor.show_profile())")
    passwords = world.execute("print(apis.supervisor.show_account_passwords())")

    # Identify which apps are relevant from the task instruction
    app_keywords = {
        "spotify": "spotify", "venmo": "venmo", "amazon": "amazon",
        "splitwise": "splitwise", "todoist": "todoist", "file": "file_system",
        "phone": "phone", "gmail": "gmail", "simple_note": "simple_note",
    }
    relevant_apps = []
    task_lower = instruction.lower()
    for keyword, app_name in app_keywords.items():
        if keyword in task_lower:
            relevant_apps.append(app_name)
    # Always include supervisor-adjacent apps for relationship lookups
    if "roommate" in task_lower or "sibling" in task_lower or "coworker" in task_lower:
        if "phone" not in relevant_apps:
            relevant_apps.append("phone")
        if "splitwise" not in relevant_apps:
            relevant_apps.append("splitwise")

    # Gather API docs for relevant apps
    api_docs = {}
    for app in relevant_apps:
        result = world.execute(f'print(apis.api_docs.show_api_descriptions(app_name="{app}"))')
        api_docs[app] = result

    api_docs_text = "\n".join(f"## {app} APIs:\n{docs}" for app, docs in api_docs.items())

    messages = [
        {
            "role": "user",
            "content": (
                f"Complete this task: {instruction}\n\n"
                f"Supervisor profile:\n{profile}\n\n"
                f"Account passwords:\n{passwords}\n\n"
                f"Available APIs:\n{api_docs_text}\n\n"
                f"Write Python code to complete this task. Remember:\n"
                f"- `apis` is already available, do NOT import it\n"
                f"- Login with username=email, password=pwd — store the access_token\n"
                f"- Pass access_token to every authenticated API call\n"
                f"- Handle pagination: keep calling with page=2,3,... until empty\n"
                f"- Call apis.supervisor.complete_task() or complete_task(answer=...) when done"
            ),
        }
    ]

    for step in range(MAX_STEPS):
        response = call_llm(messages)
        code = extract_code(response)

        output = world.execute(code)

        if world.task_completed():
            break

        messages.append({"role": "assistant", "content": response})
        messages.append({
            "role": "user",
            "content": f"Execution output:\n{output}\n\nContinue with the next step. Write only Python code.",
        })
