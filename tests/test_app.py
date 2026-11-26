"""Unit tests for AI Study Buddy (Notes to Quiz)."""

from __future__ import annotations

import json
import unittest

from src.exporters import study_pack_to_json, study_pack_to_markdown
from src.file_parser import clean_notes_text, extract_text_from_bytes
from src.quiz_generator import SAMPLE_NOTES, generate_study_pack


class TestFileParser(unittest.TestCase):
    def test_extract_txt_notes(self) -> None:
        raw = b"Line 1: Transformers use self-attention.\r\n\r\nLine 2: RAG reduces hallucinations."
        extracted = extract_text_from_bytes("notes.txt", raw)
        self.assertIn("Transformers use self-attention.", extracted)
        self.assertIn("RAG reduces hallucinations.", extracted)

    def test_unsupported_extension_raises(self) -> None:
        with self.assertRaises(ValueError):
            extract_text_from_bytes("slides.pptx", b"dummy")

    def test_empty_file_raises(self) -> None:
        with self.assertRaises(ValueError):
            extract_text_from_bytes("notes.md", b"")

    def test_clean_notes_truncates_to_limit(self) -> None:
        long_text = "A" * 500
        self.assertEqual(len(clean_notes_text(long_text, max_chars=120)), 120)


class TestQuizGeneratorAndExporters(unittest.TestCase):
    def test_offline_study_pack_generation(self) -> None:
        pack, mode = generate_study_pack(
            SAMPLE_NOTES,
            num_questions=6,
            difficulty="Medium",
            question_format="Mixed",
            use_offline_mode=True,
        )
        self.assertIn("Offline Demo Mode", mode)
        self.assertEqual(len(pack.questions), 6)
        self.assertGreaterEqual(len(pack.summary_points), 1)
        self.assertGreaterEqual(len(pack.flashcards), 1)

        for question in pack.questions:
            self.assertIn(question.correct_answer, question.options)
            if question.question_type == "True/False":
                self.assertEqual(question.options, ["True", "False"])
            else:
                self.assertEqual(len(question.options), 4)

    def test_short_notes_raise_validation_error(self) -> None:
        with self.assertRaises(ValueError):
            generate_study_pack("Too short", use_offline_mode=True)

    def test_exporters_produce_valid_outputs(self) -> None:
        pack, _ = generate_study_pack(
            SAMPLE_NOTES,
            num_questions=4,
            question_format="Multiple Choice",
            use_offline_mode=True,
        )
        md = study_pack_to_markdown(pack)
        self.assertIn("## Practice Quiz", md)
        self.assertIn("## Answer Key & Explanations", md)

        raw_json = study_pack_to_json(pack)
        parsed = json.loads(raw_json)
        self.assertEqual(len(parsed["questions"]), 4)


if __name__ == "__main__":
    unittest.main()
