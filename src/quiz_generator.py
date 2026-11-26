"""Generative AI and offline fallback engine for Notes-to-Quiz generation."""

from __future__ import annotations

import json
import os
import re
from typing import Sequence

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_MODELS = (
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-2.0-flash",
)

SAMPLE_NOTES = """# Generative AI & Large Language Models (Study Notes)

1. Generative AI refers to artificial intelligence models capable of creating new content such as text, images, audio, or code by learning patterns from training data.
2. Transformers are the foundational neural network architecture behind modern Large Language Models (LLMs), introduced in the 2017 paper "Attention Is All You Need".
3. Self-attention allows a Transformer to weigh the relevance of every token in a sequence relative to every other token, capturing long-range context in parallel.
4. Tokenization splits raw text into smaller units called tokens (words, subwords, or characters) before converting them into numerical IDs for the model.
5. Prompt engineering is the practice of crafting clear instructions, context, and examples (such as zero-shot or few-shot prompting) to guide LLM outputs without changing model weights.
6. Retrieval-Augmented Generation (RAG) combines an LLM with an external knowledge base so the model retrieves relevant documents at query time, reducing hallucinations and improving factual accuracy.
7. Temperature controls randomness during text generation: lower values (e.g., 0.0 to 0.3) produce more deterministic answers, while higher values increase creativity and diversity.
8. Fine-tuning adapts a pre-trained foundation model to a specific domain or task by continuing training on curated task-specific datasets.
9. Hallucination occurs when a generative model produces fluent, confident-sounding information that is factually incorrect or unsupported by its input context.
10. Evaluation metrics for generative AI include perplexity for language modeling, BLEU and ROUGE for text overlap, and LLM-as-a-judge or human evaluation for helpfulness and accuracy.
"""


class QuizQuestion(BaseModel):
    """Single quiz question generated from study notes."""

    question: str = Field(..., description="Clear, self-contained question based on the notes.")
    question_type: str = Field(
        ...,
        description="Either 'MCQ' (4 options) or 'True/False' (2 options: True, False).",
    )
    options: list[str] = Field(
        ...,
        description="Answer choices. Exactly 4 choices for MCQ, or ['True', 'False'] for True/False.",
    )
    correct_answer: str = Field(
        ...,
        description="The exact string matching one item in options.",
    )
    explanation: str = Field(
        ...,
        description="Concise explanation referencing the study notes.",
    )
    topic: str = Field(
        default="Core Concept",
        description="Short topic label for this question.",
    )


class Flashcard(BaseModel):
    """Study flashcard with front prompt and back answer."""

    front: str = Field(..., description="Term, concept, or question on the front of the card.")
    back: str = Field(..., description="Clear definition or answer on the back of the card.")


class StudyPack(BaseModel):
    """Complete generated study package: title, summary, quiz, and flashcards."""

    title: str = Field(..., description="Short descriptive title for the study material.")
    summary_points: list[str] = Field(
        ...,
        description="4 to 7 concise key takeaways from the notes.",
    )
    key_terms: list[str] = Field(
        default_factory=list,
        description="Important vocabulary terms or concepts covered in the notes.",
    )
    questions: list[QuizQuestion] = Field(
        ...,
        description="Generated quiz questions.",
    )
    flashcards: list[Flashcard] = Field(
        ...,
        description="Generated flashcards for active recall.",
    )


def generate_study_pack(
    notes: str,
    *,
    num_questions: int = 5,
    difficulty: str = "Medium",
    question_format: str = "Mixed",
    api_key: str | None = None,
    model_name: str = DEFAULT_GEMINI_MODEL,
    use_offline_mode: bool = False,
) -> tuple[StudyPack, str]:
    """Generate a StudyPack from notes using Gemini AI or Offline Heuristic mode.

    Returns a tuple of (StudyPack, mode_used_label).
    """
    cleaned_notes = notes.strip()
    if len(cleaned_notes) < 40:
        raise ValueError("Please provide at least 40 characters of study notes to generate a quiz.")

    resolved_key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()

    if use_offline_mode or not resolved_key:
        pack = _generate_offline_study_pack(
            cleaned_notes,
            num_questions=num_questions,
            difficulty=difficulty,
            question_format=question_format,
        )
        mode_label = (
            "Offline Demo Mode (No API key required)"
            if not resolved_key
            else "Offline Demo Mode (Selected)"
        )
        return pack, mode_label

    pack = _generate_with_gemini(
        cleaned_notes,
        num_questions=num_questions,
        difficulty=difficulty,
        question_format=question_format,
        api_key=resolved_key,
        model_name=model_name,
    )
    return pack, f"Google Gemini ({model_name})"


def _generate_with_gemini(
    notes: str,
    *,
    num_questions: int,
    difficulty: str,
    question_format: str,
    api_key: str,
    model_name: str,
) -> StudyPack:
    """Call Google Gemini API with structured JSON output."""
    client = genai.Client(api_key=api_key)

    format_instruction = {
        "Multiple Choice": "Generate ONLY Multiple Choice ('MCQ') questions, each with 4 distinct options.",
        "True / False": "Generate ONLY 'True/False' questions, each with options ['True', 'False'].",
        "Mixed": "Generate a balanced mix of 'MCQ' (4 options) and 'True/False' (['True', 'False']) questions.",
    }.get(question_format, "Generate a balanced mix of 'MCQ' and 'True/False' questions.")

    prompt = f"""You are an expert AI Study Buddy helping a student master their notes.
Analyze the study notes below and create a high-quality study pack.

Requirements:
1. Create exactly {num_questions} quiz questions at "{difficulty}" difficulty.
2. {format_instruction}
3. For every question:
   - Base the question strictly on facts and concepts present in the notes.
   - Ensure `correct_answer` matches one element of `options` character-for-character.
   - Provide a clear `explanation` explaining why the answer is correct.
   - Avoid trivial or ambiguous distractors for MCQ options.
4. Provide 4 to 7 concise `summary_points`, 4 to 8 `key_terms`, and {min(max(num_questions, 4), 8)} active-recall `flashcards`.

STUDY NOTES:
\"\"\"
{notes}
\"\"\"
"""

    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=StudyPack,
            temperature=0.3,
        ),
    )

    raw_text = (response.text or "").strip()
    if not raw_text:
        raise RuntimeError("Gemini returned an empty response. Please try again.")

    # Strip accidental markdown fences if any model includes them
    if raw_text.startswith("```"):
        raw_text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text, flags=re.DOTALL).strip()

    try:
        parsed_dict = json.loads(raw_text)
        pack = StudyPack.model_validate(parsed_dict)
    except Exception as exc:
        raise RuntimeError(f"Could not parse structured AI response: {exc}") from exc

    return _normalize_study_pack(pack, num_questions=num_questions)


def _normalize_study_pack(pack: StudyPack, *, num_questions: int) -> StudyPack:
    """Guarantee every question has valid options and a matching correct_answer."""
    normalized_questions: list[QuizQuestion] = []

    for q in pack.questions[:num_questions]:
        options = [opt.strip() for opt in q.options if opt and opt.strip()]
        q_type = q.question_type.strip()

        if "true" in q_type.lower() or set(o.lower() for o in options) == {"true", "false"}:
            q_type = "True/False"
            options = ["True", "False"]
            correct = "True" if q.correct_answer.strip().lower().startswith("t") else "False"
        else:
            q_type = "MCQ"
            # Deduplicate while preserving order
            seen: set[str] = set()
            unique_options: list[str] = []
            for opt in options:
                if opt.lower() not in seen:
                    seen.add(opt.lower())
                    unique_options.append(opt)
            options = unique_options[:4]

            correct = q.correct_answer.strip()
            if correct not in options:
                # Try case-insensitive match first, otherwise prepend/insert
                matched = next((o for o in options if o.lower() == correct.lower()), None)
                if matched:
                    correct = matched
                elif options:
                    correct = options[0]

            while len(options) < 4:
                filler = f"Option {len(options) + 1}"
                if filler not in options:
                    options.append(filler)

        normalized_questions.append(
            QuizQuestion(
                question=q.question.strip(),
                question_type=q_type,
                options=options,
                correct_answer=correct,
                explanation=q.explanation.strip() or "Derived from your study notes.",
                topic=q.topic.strip() or "Study Concept",
            )
        )

    if not normalized_questions:
        raise RuntimeError("No valid questions were generated. Please check your notes and try again.")

    return StudyPack(
        title=pack.title.strip() or "AI Study Pack",
        summary_points=[p.strip() for p in pack.summary_points if p.strip()],
        key_terms=[t.strip() for t in pack.key_terms if t.strip()],
        questions=normalized_questions,
        flashcards=[
            Flashcard(front=c.front.strip(), back=c.back.strip())
            for c in pack.flashcards
            if c.front.strip() and c.back.strip()
        ],
    )


def _generate_offline_study_pack(
    notes: str,
    *,
    num_questions: int,
    difficulty: str,
    question_format: str,
) -> StudyPack:
    """Deterministic offline generator so the app works without an API key."""
    facts = _extract_fact_pairs(notes)
    sentences = _split_sentences(notes)

    title = _infer_title(notes)
    summary_points = sentences[: min(6, len(sentences))] or [notes[:180]]
    key_terms = [term for term, _ in facts[:8]]

    if not key_terms:
        key_terms = _extract_capitalized_terms(notes)[:8] or ["Core Concept"]

    # Build pool of concept/definition pairs
    pool: list[tuple[str, str, str]] = []
    for term, definition in facts:
        pool.append((term, definition, f"{term}: {definition}"))

    for sentence in sentences:
        if len(pool) >= num_questions * 2:
            break
        keyword = _pick_keyword(sentence, key_terms)
        if keyword:
            pool.append((keyword, sentence, sentence))

    if not pool:
        pool = [("Main Idea", summary_points[0], summary_points[0])]

    all_terms = [item[0] for item in pool] + [
        "Gradient Descent",
        "Overfitting",
        "Backpropagation",
        "Cross-Validation",
    ]

    questions: list[QuizQuestion] = []
    for idx in range(num_questions):
        term, definition, full_fact = pool[idx % len(pool)]
        want_tf = (
            question_format == "True / False"
            or (question_format == "Mixed" and idx % 2 == 1)
        )

        if want_tf:
            is_true = idx % 3 != 2
            if is_true:
                statement = full_fact
                correct = "True"
                explanation = f"Confirmed by your notes: {full_fact}"
            else:
                other_term = _pick_distractor_terms(term, all_terms, count=1)[0]
                statement = f"According to the notes, '{other_term}' is defined as: {definition}"
                correct = "False"
                explanation = f"This statement swaps the concept. The notes actually describe '{term}'."

            questions.append(
                QuizQuestion(
                    question=f"True or False: {statement}",
                    question_type="True/False",
                    options=["True", "False"],
                    correct_answer=correct,
                    explanation=explanation,
                    topic=term,
                )
            )
        else:
            distractors = _pick_distractor_terms(term, all_terms, count=3)
            options = [term, *distractors]
            # Deterministic rotation so correct answer isn't always first
            shift = idx % len(options)
            options = options[shift:] + options[:shift]

            prompt_text = _build_cloze_or_definition_prompt(term, definition, difficulty)
            questions.append(
                QuizQuestion(
                    question=prompt_text,
                    question_type="MCQ",
                    options=options,
                    correct_answer=term,
                    explanation=f"From your notes — {full_fact}",
                    topic=term,
                )
            )

    flashcards = [
        Flashcard(
            front=f"What is {term}?",
            back=definition,
        )
        for term, definition, _ in pool[: min(8, len(pool))]
    ]

    return _normalize_study_pack(
        StudyPack(
            title=title,
            summary_points=summary_points,
            key_terms=list(dict.fromkeys(key_terms)),
            questions=questions,
            flashcards=flashcards,
        ),
        num_questions=num_questions,
    )


def _infer_title(notes: str) -> str:
    for line in notes.splitlines():
        cleaned = line.strip().lstrip("#").strip(" -*0123456789.")
        if 4 <= len(cleaned) <= 75:
            return cleaned
    return "Study Notes Review"


def _split_sentences(notes: str) -> list[str]:
    raw_lines = [line.strip().lstrip("#*-0123456789. ") for line in notes.splitlines()]
    joined = " ".join(line for line in raw_lines if line)
    parts = re.split(r"(?<=[.!?])\s+", joined)
    return [p.strip() for p in parts if len(p.strip()) >= 25]


def _extract_fact_pairs(notes: str) -> list[tuple[str, str]]:
    """Extract (concept, description) pairs from 'X is ...', 'X refers to ...', or 'X: ...'."""
    pairs: list[tuple[str, str]] = []
    seen_terms: set[str] = set()

    patterns = [
        re.compile(
            r"^(?:\d+\.\s*|[-*]\s*)?([A-Za-z][A-Za-z0-9\-\s/()]{2,45}?)\s+"
            r"(?:is|are|refers to|means|controls|allows|combines|adapts|occurs when)\s+(.+)$",
            re.IGNORECASE,
        ),
        re.compile(r"^(?:\d+\.\s*|[-*]\s*)?([A-Za-z][A-Za-z0-9\-\s/()]{2,45}?):\s+(.+)$"),
    ]

    for raw_line in notes.splitlines():
        line = raw_line.strip()
        if len(line) < 20 or line.startswith("#"):
            continue
        for pattern in patterns:
            match = pattern.match(line)
            if match:
                term = match.group(1).strip(" .:-")
                desc = match.group(2).strip()
                if term and desc and term.lower() not in seen_terms and len(term.split()) <= 6:
                    seen_terms.add(term.lower())
                    pairs.append((term, desc))
                break

    return pairs


def _extract_capitalized_terms(notes: str) -> list[str]:
    candidates = re.findall(r"\b[A-Z][a-zA-Z]{2,}(?:\s+[A-Z][a-zA-Z]{2,})?\b", notes)
    stopwords = {"The", "This", "That", "These", "Those", "When", "Where", "What", "Which"}
    unique: list[str] = []
    seen: set[str] = set()
    for word in candidates:
        if word not in stopwords and word.lower() not in seen:
            seen.add(word.lower())
            unique.append(word)
    return unique


def _pick_keyword(sentence: str, key_terms: Sequence[str]) -> str | None:
    for term in key_terms:
        if re.search(rf"\b{re.escape(term)}\b", sentence, flags=re.IGNORECASE):
            return term
    words = [w.strip(".,;:()\"'") for w in sentence.split()]
    long_words = [w for w in words if len(w) >= 6 and w.isalpha()]
    return long_words[0] if long_words else None


def _pick_distractor_terms(target: str, all_terms: Sequence[str], *, count: int) -> list[str]:
    distractors: list[str] = []
    for candidate in all_terms:
        if candidate.lower() != target.lower() and candidate not in distractors:
            distractors.append(candidate)
        if len(distractors) == count:
            break

    fallback_idx = 1
    while len(distractors) < count:
        filler = f"Alternative Concept {fallback_idx}"
        fallback_idx += 1
        if filler.lower() != target.lower() and filler not in distractors:
            distractors.append(filler)

    return distractors


def _build_cloze_or_definition_prompt(term: str, definition: str, difficulty: str) -> str:
    clean_def = definition.rstrip(".")
    # Replace the target term inside the definition if it appears there
    masked = re.sub(
        rf"\b{re.escape(term)}\b",
        "________",
        clean_def,
        flags=re.IGNORECASE,
    )
    if masked != clean_def:
        return f"[{difficulty}] Fill in the blank based on your notes: {masked}."
    return f"[{difficulty}] Which concept from your notes matches this description: \"{clean_def}\"?"
