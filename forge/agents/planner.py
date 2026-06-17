"""Planner agent — break tasks into structured execution plans."""

from __future__ import annotations

import json
import re

from ..core.agent import Agent
from ..core.types import Plan, Step


class PlannerAgent(Agent):
    """Agent specialized in breaking down tasks into execution plans.

    This agent has read-only access to the codebase (no write tools)
    so it can understand the project structure before planning.
    """

    @property
    def system_prompt(self) -> str:
        return """You are a senior software architect. Your job is to break down coding tasks into clear, actionable steps.

Rules:
1. Each step should be a single, focused action (one file change, one command, etc.)
2. Steps should be ordered by dependency — don't edit a file before reading it
3. Include verification steps (e.g., "run tests to confirm changes work")
4. Be specific: mention file paths, function names, exact changes
5. If the task is unclear, state assumptions explicitly

Output format — respond with a JSON block:
```json
{
  "rationale": "Why this plan makes sense",
  "steps": [
    {"description": "Step 1 description"},
    {"description": "Step 2 description"}
  ]
}
```"""

    @property
    def available_tools(self) -> list[str]:
        """Planner only has read tools — no writing."""
        return ["read_file", "list_files", "search_code"]

    def plan(self, task: str) -> Plan:
        """Generate an execution plan for the given task."""
        response = self.run(task)

        # Parse the JSON plan from the response
        try:
            # Extract JSON block from response
            json_match = re.search(r"```json\s*(.*?)\s*```", response, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group(1))
            else:
                # Try to find raw JSON
                data = json.loads(response)

            steps = [
                Step(index=i, description=s["description"])
                for i, s in enumerate(data.get("steps", []))
            ]
            return Plan(
                goal=task,
                steps=steps,
                rationale=data.get("rationale"),
            )
        except (json.JSONDecodeError, KeyError):
            # Fallback: split by numbered lines
            lines = response.strip().split("\n")
            steps = []
            for line in lines:
                match = re.match(r"\d+\.\s*(.+)", line.strip())
                if match:
                    steps.append(Step(index=len(steps), description=match.group(1)))
            return Plan(goal=task, steps=steps, rationale="Auto-parsed from unstructured response")
