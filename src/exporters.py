"""Export helpers for downloading quizzes and study notes."""

from __future__ import annotations

import json

from src.quiz_generator import StudyPack


def study_pack_to_markdown(pack: StudyPack) -> str:
    """Format a StudyPack into a clean Markdown study guide with an answer key."""
    lines: list[str] = [f"# {pack.title}", ""]

    if pack.summary_points:
        lines.append("## Key Summary")
        for point in pack.summary_points:
            lines.append(f"- {point}")
        lines.append("")

    if pack.key_terms:
        lines.append("## Key Terms")
        lines.append(", ".join(f"`{term}`" for term in pack.key_terms))
        lines.append("")

    if pack.questions:
        lines.append("## Practice Quiz")
        for idx, q in enumerate(pack.questions, start=1):
            lines.append(f"### Q{idx}. {q.question}")
            for opt_idx, option in enumerate(q.options):
                letter = chr(65 + opt_idx)
                lines.append(f"- **{letter}.** {option}")
            lines.append("")

        lines.append("## Answer Key & Explanations")
        for idx, q in enumerate(pack.questions, start=1):
            lines.append(f"- **Q{idx}:** {q.correct_answer} — {q.explanation}")
        lines.append("")

    if pack.flashcards:
        lines.append("## Flashcards")
        for idx, card in enumerate(pack.flashcards, start=1):
            lines.append(f"{idx}. **Front:** {card.front}  \n   **Back:** {card.back}")
        lines.append("")

    return "\n".join(lines)


def study_pack_to_json(pack: StudyPack) -> str:
    """Serialize a StudyPack into formatted JSON."""
    return json.dumps(pack.model_dump(), indent=2, ensure_ascii=False)
