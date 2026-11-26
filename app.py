"""AI Study Buddy (Notes to Quiz) — Streamlit Web Application."""

from __future__ import annotations

import os
import sys
from html import escape

_ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

import streamlit as st
from dotenv import load_dotenv

from src.exporters import study_pack_to_json, study_pack_to_markdown
from src.file_parser import SUPPORTED_EXTENSIONS, clean_notes_text, extract_text_from_bytes
from src.quiz_generator import (
    DEFAULT_GEMINI_MODEL,
    GEMINI_MODELS,
    SAMPLE_NOTES,
    StudyPack,
    generate_study_pack,
)

load_dotenv()

st.set_page_config(
    page_title="AI Study Buddy | Notes to Quiz",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _get_configured_api_key() -> str:
    """Safely read GEMINI_API_KEY from Streamlit secrets or environment variables."""
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY", "")
        if secret_key:
            return str(secret_key).strip()
    except Exception:
        # st.secrets raises if no secrets.toml exists locally; safe to ignore.
        pass
    return os.getenv("GEMINI_API_KEY", "").strip()


def _init_session_state() -> None:
    defaults: dict[str, object] = {
        "notes_input": "",
        "study_pack": None,
        "mode_used": "",
        "quiz_version": 0,
        "quiz_submitted": False,
        "flashcard_idx": 0,
        "flashcard_flipped": False,
        "mastered_cards": set(),
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _load_sample_notes() -> None:
    st.session_state["notes_input"] = SAMPLE_NOTES


def _clear_notes() -> None:
    st.session_state["notes_input"] = ""
    st.session_state["study_pack"] = None
    st.session_state["quiz_submitted"] = False
    st.session_state["mode_used"] = ""


def _reset_quiz_attempt() -> None:
    st.session_state["quiz_version"] += 1
    st.session_state["quiz_submitted"] = False


def _prev_flashcard(total: int) -> None:
    st.session_state["flashcard_idx"] = (st.session_state["flashcard_idx"] - 1) % total
    st.session_state["flashcard_flipped"] = False


def _next_flashcard(total: int) -> None:
    st.session_state["flashcard_idx"] = (st.session_state["flashcard_idx"] + 1) % total
    st.session_state["flashcard_flipped"] = False


def _toggle_flashcard() -> None:
    st.session_state["flashcard_flipped"] = not st.session_state["flashcard_flipped"]


def _toggle_mastered(idx: int) -> None:
    mastered: set[int] = set(st.session_state["mastered_cards"])
    if idx in mastered:
        mastered.remove(idx)
    else:
        mastered.add(idx)
    st.session_state["mastered_cards"] = mastered


def _inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .hero-card {
            background: linear-gradient(135deg, #4f46e5 0%, #2563eb 100%);
            color: #ffffff;
            padding: 1.4rem 1.8rem;
            border-radius: 14px;
            margin-bottom: 1.2rem;
        }
        .hero-card h1 {
            margin: 0;
            font-size: 1.9rem;
            font-weight: 700;
        }
        .hero-card p {
            margin: 0.4rem 0 0 0;
            opacity: 0.92;
            font-size: 1rem;
        }
        .flashcard-box {
            border: 2px solid #4f46e5;
            border-radius: 16px;
            padding: 2.2rem 1.8rem;
            min-height: 200px;
            display: flex;
            flex-direction: column;
            justify-content: center;
            align-items: center;
            text-align: center;
            background-color: #f8fafc;
            color: #0f172a;
            margin: 0.8rem 0;
        }
        .flashcard-label {
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-size: 0.78rem;
            font-weight: 700;
            color: #4f46e5;
            margin-bottom: 0.75rem;
        }
        .flashcard-text {
            font-size: 1.22rem;
            line-height: 1.5;
            font-weight: 500;
        }
        .term-badge {
            display: inline-block;
            background-color: #eef2ff;
            color: #3730a3;
            border: 1px solid #c7d2fe;
            padding: 0.28rem 0.68rem;
            border-radius: 999px;
            font-size: 0.85rem;
            font-weight: 600;
            margin: 0.2rem 0.25rem 0.2rem 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar() -> tuple[str, str, bool, int, str, str]:
    configured_key = _get_configured_api_key()

    with st.sidebar:
        st.header("⚙️ Configuration")

        user_api_key = st.text_input(
            "Gemini API Key",
            type="password",
            placeholder="AIza... (optional for Demo Mode)",
            help=(
                "Enter your Google Gemini API key, or leave blank to use Offline Demo Mode. "
                "When deployed on Streamlit Cloud, you can store GEMINI_API_KEY in Secrets."
            ),
        ).strip()

        effective_key = user_api_key or configured_key
        if user_api_key:
            st.success("Using API key entered in sidebar.")
        elif configured_key:
            st.success("Loaded GEMINI_API_KEY from environment / Secrets.")
        else:
            st.info("No API key detected — Offline Demo Mode is ready out-of-the-box.")

        model_name = st.selectbox(
            "Gemini Model",
            options=list(GEMINI_MODELS),
            index=GEMINI_MODELS.index(DEFAULT_GEMINI_MODEL),
            disabled=not bool(effective_key),
        )

        use_offline = st.checkbox(
            "Use Offline Demo Mode",
            value=not bool(effective_key),
            help="Generates structured quizzes & flashcards locally without calling an external API.",
        )

        st.divider()
        st.subheader("🎯 Quiz Settings")
        num_questions = st.slider("Number of questions", min_value=3, max_value=15, value=5)
        difficulty = st.select_slider(
            "Difficulty",
            options=["Easy", "Medium", "Hard"],
            value="Medium",
        )
        question_format = st.radio(
            "Question format",
            options=["Mixed", "Multiple Choice", "True / False"],
            index=0,
        )

        st.divider()
        st.caption(
            "Supported uploads: `.txt`, `.md`, `.pdf`, `.docx`  \n"
            "Built for Generative AI Assignment."
        )

    return effective_key, model_name, use_offline, num_questions, difficulty, question_format


def _render_notes_input() -> str:
    st.subheader("1️⃣ Add Your Study Notes")

    input_tab_paste, input_tab_upload = st.tabs(["✍️ Paste Notes", "📄 Upload Document"])

    with input_tab_paste:
        btn_col1, btn_col2, _ = st.columns([1.4, 1, 3.6])
        with btn_col1:
            st.button(
                "📚 Load Sample Notes",
                on_click=_load_sample_notes,
                use_container_width=True,
            )
        with btn_col2:
            st.button(
                "🗑️ Clear",
                on_click=_clear_notes,
                use_container_width=True,
            )

        pasted_text = st.text_area(
            "Paste lecture notes, textbook excerpts, or bullet points:",
            key="notes_input",
            height=240,
            placeholder="Paste at least a few sentences or bullet points from your study material...",
        )

    uploaded_text = ""
    with input_tab_upload:
        uploaded_file = st.file_uploader(
            "Upload your study file",
            type=[ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS],
            help="Text-based PDFs, Word documents (.docx), Markdown (.md), or plain text (.txt).",
        )
        if uploaded_file is not None:
            try:
                uploaded_text = extract_text_from_bytes(
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                )
                st.success(
                    f"Extracted **{len(uploaded_text):,}** characters from `{uploaded_file.name}`."
                )
                with st.expander("Preview extracted text"):
                    st.text(uploaded_text[:3000] + ("..." if len(uploaded_text) > 3000 else ""))
            except ValueError as err:
                st.error(str(err))
            except Exception as err:
                st.error(f"Failed to read file: {err}")

    # Prefer uploaded file text if a file is currently uploaded and paste box is empty;
    # otherwise if both exist, let the user know which one is used.
    if uploaded_text and pasted_text.strip():
        source_choice = st.radio(
            "Both pasted notes and an uploaded file are present. Which source should be used?",
            options=["Uploaded Document", "Pasted Notes"],
            horizontal=True,
        )
        return uploaded_text if source_choice == "Uploaded Document" else clean_notes_text(pasted_text)

    return uploaded_text or clean_notes_text(pasted_text)


def _render_quiz_tab(pack: StudyPack) -> None:
    version = st.session_state["quiz_version"]
    submitted = st.session_state["quiz_submitted"]

    st.subheader(f"📝 {pack.title}")
    st.caption(f"Total Questions: {len(pack.questions)} • Select an option for each question, then submit.")

    user_answers: dict[int, str | None] = {}

    for idx, q in enumerate(pack.questions):
        with st.container(border=True):
            st.markdown(f"**Q{idx + 1}. {q.question}**  \n*Topic: {q.topic} • Type: {q.question_type}*")
            choice = st.radio(
                label=f"Question {idx + 1}",
                options=q.options,
                index=None,
                key=f"q_choice_{version}_{idx}",
                label_visibility="collapsed",
                disabled=submitted,
            )
            user_answers[idx] = choice

            if submitted:
                if choice == q.correct_answer:
                    st.success(f"✅ Correct! {q.explanation}")
                elif choice is None:
                    st.warning(
                        f"⚠️ Not answered. **Correct answer:** {q.correct_answer}  \n"
                        f"{q.explanation}"
                    )
                else:
                    st.error(
                        f"❌ Incorrect (you chose `{choice}`). "
                        f"**Correct answer:** `{q.correct_answer}`  \n"
                        f"{q.explanation}"
                    )

    col_submit, col_retry, _ = st.columns([1.2, 1.2, 3.6])
    with col_submit:
        if st.button("✅ Submit Quiz", type="primary", disabled=submitted, use_container_width=True):
            st.session_state["quiz_submitted"] = True
            st.rerun()
    with col_retry:
        if st.button("🔄 Retake Quiz", on_click=_reset_quiz_attempt, use_container_width=True):
            pass

    if submitted:
        total = len(pack.questions)
        correct_count = sum(
            1 for idx, q in enumerate(pack.questions) if user_answers.get(idx) == q.correct_answer
        )
        pct = round((correct_count / total) * 100) if total else 0

        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("Score", f"{correct_count} / {total}")
        m2.metric("Accuracy", f"{pct}%")
        m3.metric(
            "Result",
            "Excellent!" if pct >= 80 else ("Good Effort" if pct >= 50 else "Keep Studying"),
        )
        st.progress(pct / 100)


def _render_flashcards_tab(pack: StudyPack) -> None:
    cards = pack.flashcards
    if not cards:
        st.info("No flashcards were generated for this study pack.")
        return

    total = len(cards)
    idx = st.session_state["flashcard_idx"] % total
    card = cards[idx]
    flipped = st.session_state["flashcard_flipped"]
    mastered: set[int] = st.session_state["mastered_cards"]

    st.subheader("🗂️ Active Recall Flashcards")
    st.progress(len(mastered) / total, text=f"Mastered {len(mastered)} of {total} cards")

    side_label = "Answer / Back" if flipped else "Question / Front"
    card_text = escape(card.back if flipped else card.front)
    status_badge = " ✅ Mastered" if idx in mastered else ""

    st.markdown(
        f"""
        <div class="flashcard-box">
            <div class="flashcard-label">Card {idx + 1} of {total} • {side_label}{status_badge}</div>
            <div class="flashcard-text">{card_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.button(
            "⬅️ Previous",
            on_click=_prev_flashcard,
            args=(total,),
            use_container_width=True,
        )
    with c2:
        st.button(
            "🔁 Flip Card",
            on_click=_toggle_flashcard,
            type="primary",
            use_container_width=True,
        )
    with c3:
        st.button(
            "⭐ Unmark Mastered" if idx in mastered else "⭐ Mark Mastered",
            on_click=_toggle_mastered,
            args=(idx,),
            use_container_width=True,
        )
    with c4:
        st.button(
            "Next ➡️",
            on_click=_next_flashcard,
            args=(total,),
            use_container_width=True,
        )


def _render_summary_tab(pack: StudyPack) -> None:
    st.subheader("📌 Key Summary & Cheat Sheet")
    for point in pack.summary_points:
        st.markdown(f"- {point}")

    if pack.key_terms:
        st.markdown("#### 🏷️ Key Terms")
        badges_html = "".join(
            f'<span class="term-badge">{escape(term)}</span>' for term in pack.key_terms
        )
        st.markdown(badges_html, unsafe_allow_html=True)

    st.divider()
    st.subheader("⬇️ Export Study Pack")

    md_content = study_pack_to_markdown(pack)
    json_content = study_pack_to_json(pack)

    dl1, dl2, _ = st.columns([1.4, 1.4, 3.2])
    with dl1:
        st.download_button(
            label="📄 Download Markdown (.md)",
            data=md_content,
            file_name="ai_study_buddy_quiz.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            label="🧾 Download JSON (.json)",
            data=json_content,
            file_name="ai_study_buddy_quiz.json",
            mime="application/json",
            use_container_width=True,
        )


def main() -> None:
    _init_session_state()
    _inject_custom_css()

    st.markdown(
        """
        <div class="hero-card">
            <h1>🎓 AI Study Buddy — Notes to Quiz</h1>
            <p>Transform lecture notes, PDFs, and Word docs into interactive quizzes, flashcards, and concise study summaries.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    api_key, model_name, use_offline, num_questions, difficulty, question_format = _render_sidebar()
    active_notes = _render_notes_input()

    gen_col, info_col = st.columns([1.6, 4.4])
    with gen_col:
        generate_clicked = st.button(
            "✨ Generate Quiz & Study Pack",
            type="primary",
            use_container_width=True,
        )
    with info_col:
        if active_notes:
            word_count = len(active_notes.split())
            st.caption(f"Ready: **{word_count:,} words** ({len(active_notes):,} characters) loaded.")
        else:
            st.caption("Tip: Click **Load Sample Notes** above to try the app immediately.")

    if generate_clicked:
        if len(active_notes.strip()) < 40:
            st.warning("Please paste or upload at least 40 characters of study notes first.")
        else:
            with st.spinner("Generating personalized quiz, flashcards, and summary..."):
                try:
                    pack, mode_used = generate_study_pack(
                        active_notes,
                        num_questions=num_questions,
                        difficulty=difficulty,
                        question_format=question_format,
                        api_key=api_key,
                        model_name=model_name,
                        use_offline_mode=use_offline,
                    )
                    st.session_state["study_pack"] = pack
                    st.session_state["mode_used"] = mode_used
                    st.session_state["quiz_version"] += 1
                    st.session_state["quiz_submitted"] = False
                    st.session_state["flashcard_idx"] = 0
                    st.session_state["flashcard_flipped"] = False
                    st.session_state["mastered_cards"] = set()
                except Exception as exc:
                    st.error(f"Could not generate study pack: {exc}")

    pack: StudyPack | None = st.session_state.get("study_pack")
    if pack is not None:
        st.divider()
        mode_used = st.session_state.get("mode_used", "")
        if mode_used:
            st.caption(f"Generated using: **{mode_used}**")

        tab_quiz, tab_cards, tab_summary = st.tabs(
            ["📝 Interactive Quiz", "🗂️ Flashcards", "📌 Summary & Export"]
        )
        with tab_quiz:
            _render_quiz_tab(pack)
        with tab_cards:
            _render_flashcards_tab(pack)
        with tab_summary:
            _render_summary_tab(pack)


if __name__ == "__main__":
    main()
