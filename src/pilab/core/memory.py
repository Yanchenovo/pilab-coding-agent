"""Project memory (AGENTS.md) and on-demand Skill discovery and loading."""

from __future__ import annotations

from pathlib import Path


def load_project_rules(workspace: Path) -> str:
    """Load project rules from AGENTS.md in the workspace if present."""
    agents_file = workspace / "AGENTS.md"
    if agents_file.is_file():
        return agents_file.read_text(encoding="utf-8").strip()
    return ""


def discover_skills(workspace: Path) -> dict[str, dict[str, str]]:
    """Discover all available skills in .agents/skills/*/SKILL.md."""
    skills: dict[str, dict[str, str]] = {}
    search_dirs = [
        workspace / ".agents" / "skills",
        Path.cwd() / ".agents" / "skills",
    ]
    for base_dir in search_dirs:
        if not base_dir.is_dir():
            continue
        for skill_dir in base_dir.iterdir():
            if not skill_dir.is_dir():
                continue
            skill_file = skill_dir / "SKILL.md"
            if not skill_file.is_file():
                continue
            text = skill_file.read_text(encoding="utf-8")
            name = skill_dir.name
            description = ""
            if text.startswith("---"):
                parts = text.split("---", 2)
                if len(parts) >= 3:
                    frontmatter = parts[1]
                    for line in frontmatter.splitlines():
                        if line.startswith("name:"):
                            name = line.split(":", 1)[1].strip()
                        elif line.startswith("description:"):
                            description = line.split(":", 1)[1].strip()
            rel_path = (
                str(skill_file.relative_to(workspace))
                if skill_file.is_relative_to(workspace)
                else str(skill_file)
            )
            skills[name] = {
                "name": name,
                "description": description,
                "path": rel_path,
                "dir_path": str(skill_dir),
                "file_path": str(skill_file),
                "content": text,
            }
    return skills


def build_system_prompt(
    workspace: Path,
    base_prompt: str,
    active_skills: list[str] | None = None,
    planning: bool = False,
    execution: bool = False,
    extra_sections: list[str] | None = None,
) -> str:
    """Build dynamic system prompt integrating base instructions, project rules, and skills."""
    sections: list[str] = [base_prompt]

    if planning:
        sections.append(
            "Mode: PLANNING (READ-ONLY).\n"
            "Investigate and propose; do not implement.\n"
            "Read the relevant files before recommending changes.\n"
            "If a missing requirement changes the approach, ask the user.\n"
            "Recommend one approach and identify the files it affects.\n"
            "Wait for implementation approval before changing project code.\n"
            "Write a concise plan with a goal and ordered implementation steps.\n"
            "For each step, name the file and describe the intended change.\n"
            "Include focused checks and their expected observable results.\n"
            "Preserve existing behavior outside the requested change.\n"
            "Present the plan for review; do not claim the work is complete."
        )
    elif execution:
        sections.append(
            "Mode: EXECUTION (APPROVED).\n"
            "Implement the approved plan using the current project files.\n"
            "Keep changes within the approved scope.\n"
            "Run the planned checks and compare results with expectations.\n"
            "Fix relevant failures, then rerun the affected checks.\n"
            "Stop when the required work and checks are complete.\n"
            "Report what changed, what passed, and anything not verified.\n"
            "If a tool result or new user request means the approved approach must change, "
            "explain why and propose an updated plan for review before continuing."
        )

    rules = load_project_rules(workspace)
    if rules:
        sections.append(f"Project rules (from AGENTS.md):\n{rules}")

    skills = discover_skills(workspace)
    active = set(active_skills or [])
    active_loaded: list[str] = []

    for name in active:
        if name in skills:
            skill = skills[name]
            active_loaded.append(
                f"Active Skill ({name}):\n{skill['content']}\n"
                f"Resolve attachments and relative paths relative to: {skill['dir_path']}"
            )

    if active_loaded:
        sections.extend(active_loaded)

    remaining_skills = [s for name, s in skills.items() if name not in active]
    if remaining_skills:
        index_lines = [f"- {s['name']}: {s['description']} (path: {s['path']})" for s in remaining_skills]
        sections.append(
            "Available skills:\n"
            + "\n".join(index_lines)
            + "\nWhen a task matches a skill, read its SKILL.md before working. "
            "Resolve referenced paths relative to that file."
        )

    if extra_sections:
        sections.extend(section for section in extra_sections if section)

    return "\n\n".join(sections)
