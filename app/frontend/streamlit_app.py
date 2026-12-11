import os
import uuid

import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
API_URL = os.getenv("BIOPATH_API_URL", "http://localhost:8000").rstrip("/")
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

st.set_page_config(page_title="BioPath", page_icon="🧬", layout="centered")
st.title("BioPath")
st.write("Your AI-powered adaptive biology learning assistant.")

try:
    health_response = httpx.get(f"{API_URL}/health", timeout=3)
    if health_response.status_code == 200:
        st.success("Backend connected")
    else:
        st.warning(f"Backend responded with HTTP {health_response.status_code}")
except httpx.RequestError:
    st.warning(f"Backend unavailable at {API_URL}. Start the FastAPI server to connect.")

st.divider()
st.header("Chapter Outline")
st.write("Upload a clear photo of a biology textbook chapter outline.")

uploaded_image = st.file_uploader(
    "Chapter outline image",
    type=["jpg", "jpeg", "png", "webp"],
    max_upload_size=10,
    help="Supported formats: JPG, PNG, and WEBP. Maximum size: 10 MB.",
)

if uploaded_image is not None:
    image_bytes = uploaded_image.getvalue()
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        st.error("The image must be 10 MB or smaller.")
    else:
        st.image(image_bytes, caption=uploaded_image.name, use_container_width=True)
        if st.button("Extract Topics", type="primary"):
            with st.spinner("Reading the visible chapter outline..."):
                try:
                    response = httpx.post(
                        f"{API_URL}/api/v1/outline/extract",
                        files={
                            "file": (
                                uploaded_image.name,
                                image_bytes,
                                uploaded_image.type or "application/octet-stream",
                            )
                        },
                        timeout=120,
                    )
                    if response.is_error:
                        detail = response.json().get("detail", "Outline extraction failed.")
                        st.error(detail)
                    else:
                        draft = response.json()
                        for topic in draft["topics"]:
                            topic["_ui_id"] = uuid.uuid4().hex
                        st.session_state["outline_draft"] = draft
                        st.session_state["saved_outline_id"] = None
                except (httpx.RequestError, ValueError):
                    st.error("Could not reach the BioPath API. Check that the backend is running.")

draft = st.session_state.get("outline_draft")
if draft:
    st.subheader("Review and edit")
    if draft.get("unreadable_text"):
        st.warning("Some text needs your review:")
        for item in draft["unreadable_text"]:
            st.write(f"- {item}")
    if draft.get("extraction_notes"):
        for note in draft["extraction_notes"]:
            st.info(note)

    updated_draft = dict(draft)
    updated_draft["chapter_title"] = st.text_input(
        "Chapter title",
        value=draft.get("chapter_title") or "",
        key="outline_chapter_title",
        placeholder="Title not identified",
    ) or None
    updated_draft["subject"] = st.text_input(
        "Subject (if shown)",
        value=draft.get("subject") or "",
        key="outline_subject",
    ) or None

    topics = list(draft["topics"])
    edited_topics = []
    removed_topic_index = None
    for index, topic in enumerate(topics):
        topic_id = topic.setdefault("_ui_id", uuid.uuid4().hex)
        with st.container(border=True):
            st.markdown(f"**Topic {index + 1}**")
            title = st.text_input(
                "Topic title",
                value=topic["title"],
                key=f"topic-title-{topic_id}",
            )
            section_number = st.text_input(
                "Section number",
                value=topic.get("section_number") or "",
                key=f"topic-section-{topic_id}",
            )
            subtopics_text = st.text_area(
                "Subtopics (one per line)",
                value="\n".join(topic.get("subtopics", [])),
                key=f"topic-subtopics-{topic_id}",
            )
            needs_review = st.checkbox(
                "Needs review",
                value=topic.get("needs_review", False),
                key=f"topic-review-{topic_id}",
            )
            edited_topics.append(
                {
                    "title": title.strip(),
                    "subtopics": [line.strip() for line in subtopics_text.splitlines() if line.strip()],
                    "section_number": section_number.strip() or None,
                    "confidence": topic.get("confidence"),
                    "needs_review": needs_review,
                    "_ui_id": topic_id,
                }
            )
            if st.button("Remove topic", key=f"topic-remove-{topic_id}"):
                removed_topic_index = index

    updated_draft["topics"] = edited_topics
    if removed_topic_index is not None:
        updated_draft["topics"].pop(removed_topic_index)

    changed = updated_draft != draft
    st.session_state["outline_draft"] = updated_draft
    if changed:
        st.session_state["saved_outline_id"] = None

    if removed_topic_index is not None:
        st.rerun()

    if st.button("Add topic"):
        updated_draft["topics"].append(
            {
                "title": "",
                "subtopics": [],
                "section_number": None,
                "confidence": None,
                "needs_review": True,
                "_ui_id": uuid.uuid4().hex,
            }
        )
        st.session_state["outline_draft"] = updated_draft
        st.session_state["saved_outline_id"] = None
        st.rerun()

    saved_id = st.session_state.get("saved_outline_id")
    if saved_id:
        st.success(f"Confirmed outline saved (ID {saved_id}).")
    elif st.button("Confirm and save outline", type="primary"):
        payload = {
            key: value
            for key, value in updated_draft.items()
            if key in {"chapter_title", "subject", "topics", "unreadable_text", "extraction_notes"}
        }
        payload["topics"] = [
            {key: value for key, value in topic.items() if key != "_ui_id"}
            for topic in payload["topics"]
        ]
        try:
            response = httpx.post(
                f"{API_URL}/api/v1/outline/confirm",
                json=payload,
                timeout=15,
            )
            if response.is_error:
                st.error(response.json().get("detail", "The outline could not be saved."))
            else:
                result = response.json()
                st.session_state["saved_outline_id"] = result["id"]
                st.success(f"Confirmed outline saved (ID {result['id']}).")
        except (httpx.RequestError, ValueError):
            st.error("Could not reach the BioPath API. Check that the backend is running.")
