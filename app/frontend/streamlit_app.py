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
                except httpx.RequestError:
                    st.error("Could not reach the BioPath API. Check that the backend is running.")
                except ValueError:
                    st.error("The BioPath API returned an invalid response. Please try again.")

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
        except httpx.RequestError:
            st.error("Could not reach the BioPath API. Check that the backend is running.")
        except ValueError:
            st.error("The BioPath API returned an invalid response. Please try again.")

st.divider()
st.header("Learning Resources")
st.write(
    "Find and review educational resources for a confirmed outline's generated curriculum."
)
default_curriculum_id = int(st.session_state.get("saved_outline_id") or 0)
curriculum_id = st.number_input(
    "Confirmed curriculum ID",
    min_value=0,
    step=1,
    value=default_curriculum_id,
    help="Phase 3 stores the curriculum with its confirmed outline; use that outline ID here.",
)

resource_action_col, curriculum_action_col = st.columns(2)
with curriculum_action_col:
    if st.button("Generate curriculum", disabled=curriculum_id == 0):
        with st.spinner("Generating the prerequisite-aware curriculum..."):
            try:
                response = httpx.post(
                    f"{API_URL}/api/v1/outline/curriculum/{int(curriculum_id)}",
                    timeout=180,
                )
                if response.is_error:
                    st.error(response.json().get("detail", "Could not generate the curriculum."))
                else:
                    st.success("Curriculum generated. You can now research resources.")
            except httpx.RequestError:
                st.error("Could not reach the BioPath API. Check that the backend is running.")
            except ValueError:
                st.error("The BioPath API returned an invalid response. Please try again.")

with resource_action_col:
    if st.button("Research Learning Resources", type="primary", disabled=curriculum_id == 0):
        with st.spinner("Searching, verifying, and evaluating resources for each topic..."):
            try:
                response = httpx.post(
                    f"{API_URL}/api/v1/resources/research/{int(curriculum_id)}",
                    timeout=300,
                )
                if response.is_error:
                    st.error(response.json().get("detail", "Resource research failed."))
                else:
                    st.session_state["resource_results"] = response.json()
                    st.session_state["resource_results_id"] = int(curriculum_id)
            except httpx.RequestError:
                st.error("Could not reach the BioPath API. Check that the backend is running.")
            except ValueError:
                st.error("The BioPath API returned an invalid response. Please try again.")

if st.button("Refresh Learning Resources", disabled=curriculum_id == 0):
    with st.spinner("Refreshing searches and evaluations..."):
        try:
            response = httpx.post(
                f"{API_URL}/api/v1/resources/refresh/{int(curriculum_id)}",
                timeout=300,
            )
            if response.is_error:
                st.error(response.json().get("detail", "Resource refresh failed."))
            else:
                st.session_state["resource_results"] = response.json()
                st.session_state["resource_results_id"] = int(curriculum_id)
        except httpx.RequestError:
            st.error("Could not reach the BioPath API. Check that the backend is running.")
        except ValueError:
            st.error("The BioPath API returned an invalid response. Please try again.")

if st.button("Load saved resources", disabled=curriculum_id == 0):
    try:
        response = httpx.get(
            f"{API_URL}/api/v1/resources/curriculum/{int(curriculum_id)}",
            timeout=30,
        )
        if response.is_error:
            st.error(response.json().get("detail", "Could not load saved resources."))
        else:
            st.session_state["resource_results"] = response.json()
            st.session_state["resource_results_id"] = int(curriculum_id)
    except httpx.RequestError:
        st.error("Could not reach the BioPath API. Check that the backend is running.")
    except ValueError:
        st.error("The BioPath API returned an invalid response. Please try again.")

resource_results = st.session_state.get("resource_results")
if resource_results and st.session_state.get("resource_results_id") == int(curriculum_id):
    if resource_results.get("chapter_title"):
        st.subheader(resource_results["chapter_title"])
    for topic_result in resource_results.get("topics", []):
        with st.expander(
            f"{topic_result['topic_title']} — {topic_result['research_status']}",
            expanded=True,
        ):
            if topic_result.get("error"):
                st.warning(topic_result["error"])
            if not topic_result.get("resources"):
                st.info("No resources met the recommendation criteria for this topic.")

            for resource in topic_result.get("resources", []):
                st.markdown(f"**{resource['title']}**")
                st.write(resource.get("description") or "No search preview available.")
                st.caption("Description above is a search preview, not verified page text.")
                st.link_button(
                    f"Open resource ({resource['domain']})",
                    resource.get("final_url") or resource["url"],
                )
                st.caption(
                    f"Difficulty: {resource['difficulty']} · "
                    f"Type: {resource['resource_type']} · "
                    f"Relevance estimate: {resource['relevance_score']}/100"
                )
                st.caption(
                    f"URL: {resource['verification_status']} · "
                    f"Source signal: {resource['source_trust_level']} · "
                    f"Evaluation: {resource['evaluation_status']}"
                )
                if resource.get("verification_note"):
                    st.caption(resource["verification_note"])
                if resource.get("topic_coverage"):
                    st.write("Topics covered: " + ", ".join(resource["topic_coverage"]))
                if resource.get("scientific_accuracy_indicators"):
                    st.write(
                        "Observed sourcing signals (not fact-checked): "
                        + "; ".join(resource["scientific_accuracy_indicators"])
                    )
                if resource.get("evaluation_explanation"):
                    st.write("Why selected: " + resource["evaluation_explanation"])
                if resource.get("evaluation_notes"):
                    for note in resource["evaluation_notes"]:
                        st.caption(note)
                st.caption(
                    "Gemini's relevance and quality assessment is an estimate, not "
                    "independent scientific fact-checking."
                )

            for resource in topic_result.get("unverified_resources", []):
                with st.expander(
                    f"Not fully verified: {resource['title']} "
                    f"({resource['verification_status']})"
                ):
                    st.write(resource.get("description") or "No search preview available.")
                    st.caption("Search preview only; page content was not fully evaluated.")
                    st.caption(
                        f"Domain: {resource['domain'] or 'unknown'} · "
                        f"Source signal: {resource['source_trust_level']} · "
                        f"Evaluation: {resource['evaluation_status']}"
                    )
                    if resource.get("verification_note"):
                        st.caption(resource["verification_note"])
                    if resource.get("final_url") or resource.get("url"):
                        st.link_button(
                            "Open candidate page",
                            resource.get("final_url") or resource["url"],
                        )
                    for note in resource.get("evaluation_notes", []):
                        st.caption(note)
