"""Reviewer agent — verify code changes and provide feedback."""

from __future__ import annotations

import json
import re

from ..core.agent import Agent


class ReviewerAgent(Agent):
    """Agent specialized in reviewing code changes.

    Read-only access — it inspects but never modifies.
    """

    @property
    def system_prompt(self) -> str:
        return """You are a senior code reviewer. You verify that code changes are correct, complete, and follow best practices.

Review criteria:
1. **Correctness**: Does the code do what was intended? Are there logic errors?
2. **Completeness**: Were all parts of the task addressed? Missing edge cases?
3. **Quality**: Is the code clean, readable, well-structured? Any code smells?
4. **Safety**: Any security issues, data loss risks, or breaking changes?
5. **Testing**: Are there tests? Do they pass?

Output format — respond with a JSON block:
```json
{
  "approved": true/false,
  "summary": "Brief summary of what was done",
  "issues": ["Issue 1", "Issue 2"],
  "feedback": "Specific suggestions for improvement (empty if approved)"
}
```"""

    @property
    def available_tools(self) -> list[str]:
        """Reviewer only reads — no writing or command execution."""
        return ["read_file", "list_files", "search_code"]

    def review(self, original_task: str, step_description: str, step_output: str) -> dict:
        """Review a completed step and return structured feedback."""
        prompt = (
            f"## Original Task\n{original_task}\n\n"
            f"## Step Completed\n{step_description}\n\n"
            f"## Step Output\n{step_output}\n\n"
            f"Please review this step. Check the current state of the codebase if needed."
        )
        response = self.run(prompt)

        try:
            json_match = re.search(r"```json\s*(.*?)\s*```", response, re.DOTALL)
            if json_match:
                return json.loads(json_match.group(1))
            return json.loads(response)
        except (json.JSONDecodeError, KeyError):
            # Fallback: simple heuristic
            approved = "approved" in response.lower() or "looks good" in response.lower()
            return {
                "approved": approved,
                "summary": response[:200],
                "issues": [],
                "feedback": "" if approved else response,
            }
