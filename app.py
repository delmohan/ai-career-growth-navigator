"""
AI Career Growth Navigator - Streamlit application.

Stage 2:
- Resume PDF upload
- Resume text extraction
- Candidate Profile Agent
"""

from __future__ import annotations

import streamlit as st

from agents.profile_agent import create_candidate_profile
from agents.skill_gap_agent import perform_skill_gap_analysis
from ml.predict import predict_job_readiness
from rag.retriever import retrieve_learning_resources
from rag.generator import generate_learning_recommendations
from graph.career_planner_graph import career_planner_graph
from resume.parser import extract_text_from_pdf
from utils.config import ConfigError, load_settings
from utils.llm_client import test_llm_connection


st.set_page_config(
    page_title="AI Career Growth Navigator",
    page_icon="🧭",
    layout="wide",
)


# ============================================================
# HEADER
# ============================================================

st.title("🧭 AI Career Growth Navigator")

st.caption(
    "Agentic AI + RAG + ML career copilot — upload your resume, "
    "pick a target role, and get a personalized skill-gap analysis, "
    "learning roadmap, and mock interview."
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("⚙️ System Status")

    try:
        settings = load_settings()

        st.success(
            f"Config loaded.\n\n"
            f"LLM Provider: **{settings.llm_provider}**"
        )

    except ConfigError as e:

        settings = None

        st.error(f"Configuration error:\n\n{e}")

        st.info(
            "Check your .env file and API key."
        )

    if settings is not None:

        if st.button("Test LLM Connection"):

            with st.spinner("Calling the LLM API..."):

                try:

                    reply = test_llm_connection()

                    st.success(
                        f"LLM responded: {reply}"
                    )

                except Exception as e:

                    st.error(
                        f"LLM call failed: {e}"
                    )


# ============================================================
# TABS
# ============================================================

tabs = st.tabs(
    [
        "1. Resume & Target Role",
        "2. Candidate Profile",
        "3. Skill Gap",
        "4. Job Readiness Score",
        "5. Learning Recommendations",
        "6. Recommended Projects",
        "7. Career Roadmap",
        "8. Mock Interview",
        "9. Final Report",
    ]
)


# ============================================================
# TAB 1 - RESUME UPLOAD
# ============================================================

with tabs[0]:

    st.subheader("Upload Resume & Select Target Role")

    uploaded_file = st.file_uploader(
        "Upload your resume",
        type=["pdf"],
        help="Upload a text-based PDF resume.",
    )

    target_role = st.selectbox(
        "Select your target role",
        [
            "AI Engineer",
            "Machine Learning Engineer",
            "Data Scientist",
            "Data Analyst",
            "Generative AI Engineer",
            "LLM Engineer",
            "Python Developer",
            "Software Engineer",
            "Other",
        ],
    )

    if target_role == "Other":

        target_role = st.text_input(
            "Enter your target role"
        )

    if uploaded_file is not None:

        st.success(
            f"Resume uploaded: {uploaded_file.name}"
        )

        if st.button(
            "🚀 Analyze Resume",
            type="primary",
        ):

            if settings is None:

                st.error(
                    "LLM configuration is not available. "
                    "Please configure your .env file first."
                )

            elif not target_role.strip():

                st.warning(
                    "Please select or enter a target role."
                )

            else:

                try:

                    # ----------------------------------------
                    # Extract resume text
                    # ----------------------------------------

                    with st.spinner(
                        "Extracting resume text..."
                    ):

                        pdf_bytes = uploaded_file.getvalue()

                        resume_text = extract_text_from_pdf(
                            pdf_bytes
                        )

                    st.session_state["resume_text"] = resume_text
                    st.session_state["target_role"] = target_role

                    # ----------------------------------------
                    # Generate candidate profile
                    # ----------------------------------------

                    with st.spinner(
                        "AI Profile Agent is analyzing your resume..."
                    ):

                        profile = create_candidate_profile(
                            resume_text
                        )

                    st.session_state["candidate_profile"] = profile

                    st.success(
                        "Resume analyzed successfully! "
                        "Open the Candidate Profile tab."
                    )

                except Exception as e:

                    st.error(
                        f"Resume analysis failed: {e}"
                    )


# ============================================================
# TAB 2 - CANDIDATE PROFILE
# ============================================================

with tabs[1]:

    st.subheader("👤 Candidate Profile")

    profile = st.session_state.get(
        "candidate_profile"
    )

    if profile is None:

        st.info(
            "Upload a resume and analyze it to generate "
            "the Candidate Profile."
        )

    else:

        st.success(
            "Candidate profile generated successfully by AI."
        )

        # ====================================================
        # Candidate Header
        # ====================================================

        candidate_name = profile.get(
            "name",
            "Candidate",
        )

        st.markdown(
            f"""
            <div style="
                padding: 20px;
                border-radius: 12px;
                border: 1px solid rgba(128,128,128,0.25);
                margin-bottom: 20px;
            ">
                <h2 style="margin-bottom: 5px;">
                    👤 {candidate_name}
                </h2>
                <p style="margin: 0;">
                    AI-generated candidate profile
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ====================================================
        # Career Summary
        # ====================================================

        st.markdown("### 🎯 Career Summary")

        career_summary = profile.get(
            "career_summary",
            "",
        )

        if career_summary:

            st.info(
                career_summary
            )

        else:

            st.write(
                "Career summary not available."
            )

        # ====================================================
        # Education + Technical Skills
        # ====================================================

        left_col, right_col = st.columns(
            2
        )

        # ----------------------------------------------------
        # Education
        # ----------------------------------------------------

        with left_col:

            st.markdown("### 🎓 Education")

            education = profile.get(
                "education",
                [],
            )

            if education:

                for item in education:

                    institution = item.get(
                        "institution",
                        "",
                    )

                    degree = item.get(
                        "degree",
                        "",
                    )

                    cgpa = item.get(
                        "cgpa",
                        "",
                    )

                    percentage = item.get(
                        "percentage",
                        "",
                    )

                    dates = item.get(
                        "dates",
                        "",
                    )

                    st.markdown(
                        f"""
                        <div style="
                            padding: 15px;
                            margin-bottom: 12px;
                            border-radius: 10px;
                            border: 1px solid rgba(128,128,128,0.25);
                        ">

                        <h4 style="margin-bottom: 8px;">
                            🎓 {degree}
                        </h4>

                        <p style="margin: 4px 0;">
                            <b>Institution:</b> {institution}
                        </p>

                        {
                            f'<p style="margin: 4px 0;"><b>CGPA:</b> {cgpa}</p>'
                            if cgpa
                            else ""
                        }

                        {
                            f'<p style="margin: 4px 0;"><b>Percentage:</b> {percentage}</p>'
                            if percentage
                            else ""
                        }

                        {
                            f'<p style="margin: 4px 0;"><b>Duration:</b> {dates}</p>'
                            if dates
                            else ""
                        }

                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            else:

                st.write(
                    "Education information not available."
                )

        # ----------------------------------------------------
        # Technical Skills
        # ----------------------------------------------------

        with right_col:

            st.markdown("### 💻 Technical Skills")

            skills = profile.get(
                "technical_skills",
                [],
            )

            if skills:

                skill_html = ""

                for skill in skills:

                    skill_html += f"""
                    <span style="
                        display: inline-block;
                        padding: 6px 10px;
                        margin: 4px;
                        border-radius: 15px;
                        border: 1px solid rgba(128,128,128,0.35);
                        font-size: 13px;
                    ">
                        {skill}
                    </span>
                    """

                st.markdown(
                    f"""
                    <div style="
                        line-height: 2.2;
                    ">
                        {skill_html}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            else:

                st.write(
                    "Technical skills not available."
                )

        # ====================================================
        # Soft Skills
        # ====================================================

        st.markdown("### 🤝 Soft Skills")

        soft_skills = profile.get(
            "soft_skills",
            [],
        )

        if soft_skills:

            soft_html = ""

            for skill in soft_skills:

                soft_html += f"""
                <span style="
                    display: inline-block;
                    padding: 6px 10px;
                    margin: 4px;
                    border-radius: 15px;
                    border: 1px solid rgba(128,128,128,0.35);
                ">
                    {skill}
                </span>
                """

            st.markdown(
                soft_html,
                unsafe_allow_html=True,
            )

        else:

            st.write(
                "Not available in the resume."
            )

        # ====================================================
        # Projects
        # ====================================================

        st.markdown("### 🚀 Projects")

        projects = profile.get(
            "projects",
            [],
        )

        if projects:

            for project in projects:

                title = project.get(
                    "title",
                    "Untitled Project",
                )

                tech = project.get(
                    "tech",
                    "",
                )

                description = project.get(
                    "description",
                    "",
                )

                st.markdown(
                    f"""
                    <div style="
                        padding: 18px;
                        margin-bottom: 14px;
                        border-radius: 12px;
                        border: 1px solid rgba(128,128,128,0.25);
                    ">

                    <h4 style="margin-bottom: 8px;">
                        🚀 {title}
                    </h4>

                    {
                        f'<p style="margin: 6px 0;"><b>🛠️ Technologies:</b> {tech}</p>'
                        if tech
                        else ""
                    }

                    {
                        f'<p style="margin: 6px 0; line-height: 1.6;"><b>📝 Description:</b> {description}</p>'
                        if description
                        else ""
                    }

                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        else:

            st.write(
                "Projects not available."
            )

        # ====================================================
        # Certifications
        # ====================================================

        st.markdown("### 📜 Certifications")

        certifications = profile.get(
            "certifications",
            [],
        )

        if certifications:

            cert_col1, cert_col2 = st.columns(
                2
            )

            for index, certification in enumerate(
                certifications
            ):

                with (
                    cert_col1
                    if index % 2 == 0
                    else cert_col2
                ):

                    st.markdown(
                        f"""
                        <div style="
                            padding: 12px;
                            margin-bottom: 10px;
                            border-radius: 10px;
                            border: 1px solid rgba(128,128,128,0.25);
                        ">
                            📜 {certification}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        else:

            st.write(
                "Certifications not available."
            )

        # ====================================================
        # Experience
        # ====================================================

        st.markdown("### 💼 Experience")

        experience = profile.get(
            "experience",
            [],
        )

        if experience:

            for item in experience:

                role = item.get(
                    "role",
                    "",
                )

                company = item.get(
                    "company",
                    "",
                )

                location = item.get(
                    "location",
                    "",
                )

                dates = item.get(
                    "dates",
                    "",
                )

                details = item.get(
                    "details",
                    [],
                )

                st.markdown(
                    f"""
                    <div style="
                        padding: 18px;
                        margin-bottom: 14px;
                        border-radius: 12px;
                        border: 1px solid rgba(128,128,128,0.25);
                    ">

                    <h4 style="margin-bottom: 8px;">
                        💼 {role}
                    </h4>

                    <p style="margin: 4px 0;">
                        <b>🏢 Company:</b> {company}
                    </p>

                    {
                        f'<p style="margin: 4px 0;"><b>📍 Location:</b> {location}</p>'
                        if location
                        else ""
                    }

                    {
                        f'<p style="margin: 4px 0;"><b>📅 Duration:</b> {dates}</p>'
                        if dates
                        else ""
                    }

                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if details:

                    st.markdown(
                        "**Responsibilities / Work:**"
                    )

                    for detail in details:

                        st.markdown(
                            f"- {detail}"
                        )

        else:

            st.write(
                "Experience information not available."
            )

        # ====================================================
        # Achievements
        # ====================================================

        st.markdown("### 🏆 Achievements")

        achievements = profile.get(
            "achievements",
            [],
        )

        if achievements:

            for achievement in achievements:

                st.markdown(
                    f"- 🏆 {achievement}"
                )

        else:

            st.write(
                "No achievements found in the resume."
            )

        # ====================================================
        # Suggested Career Roles
        # ====================================================

        st.markdown("### 🎯 Suggested Career Roles")

        roles = profile.get(
            "target_role_suggestions",
            [],
        )

        if roles:

            role_cols = st.columns(
                3
            )

            for index, role in enumerate(
                roles
            ):

                with role_cols[
                    index % 3
                ]:

                    st.markdown(
                        f"""
                        <div style="
                            padding: 12px;
                            margin-bottom: 10px;
                            text-align: center;
                            border-radius: 10px;
                            border: 1px solid rgba(128,128,128,0.3);
                        ">
                            🎯 <b>{role}</b>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        else:

            st.write(
                "No career role suggestions available."
            )
# ============================================================
# TAB 3 - SKILL GAP
# ============================================================

with tabs[2]:

    st.subheader("Skill Gap Analysis")

    profile = st.session_state.get("candidate_profile")
    target_role = st.session_state.get("target_role")

    if profile is None:

        st.info(
            "Please upload and analyze your resume first "
            "in the Resume & Target Role tab."
        )

    elif not target_role:

        st.info(
            "Please select a target role first."
        )

    else:

        st.write(
            f"🎯 Target Role: **{target_role}**"
        )

        if st.button(
            "🔍 Analyze Skill Gap",
            type="primary"
        ):

            try:

                with st.spinner(
                    "Comparing your skills with the target role..."
                ):

                    skill_gap = perform_skill_gap_analysis(
                        profile,
                        target_role
                    )

                st.session_state["skill_gap"] = skill_gap

                st.success(
                    "Skill gap analysis completed!"
                )

            except Exception as e:

                st.error(
                    f"Skill gap analysis failed: {e}"
                )

        skill_gap = st.session_state.get(
            "skill_gap"
        )

        if skill_gap:

            st.markdown("### 📊 Skill Readiness")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Current Skill Level",
                    f"{skill_gap['average_current_level']}%"
                )

            with col2:
                st.metric(
                    "Required Skill Level",
                    f"{skill_gap['average_required_level']}%"
                )

            with col3:
                st.metric(
                    "Skill Readiness",
                    f"{skill_gap['skill_readiness']}%"
                )

            st.markdown("### 🧠 Skill-by-Skill Analysis")

            for item in skill_gap["skills"]:

                st.markdown(
                    f"**{item['skill']}**"
                )

                st.write(
                    f"Current: {item['current_level']}%  |  "
                    f"Required: {item['required_level']}%  |  "
                    f"Gap: {item['gap']}%  |  "
                    f"Priority: **{item['priority']}**"
                )

                st.progress(
                    min(
                        item["current_level"] / 100,
                        1.0
                    )
                )

            st.markdown("### 🔴 Top Skill Gaps")

            for gap in skill_gap["top_gaps"]:

                st.warning(
                    f"**{gap['skill']}** — "
                    f"{gap['gap']}% gap "
                    f"({gap['priority']})"
                )
# ============================================================
# TAB 4 — ML JOB READINESS SCORE
# ============================================================

with tabs[3]:

    st.subheader("📊 ML Job Readiness Score")

    profile = st.session_state.get("candidate_profile")
    skill_gap = st.session_state.get("skill_gap")

    if profile is None:

        st.warning(
            "Please upload a resume and generate the Candidate Profile first."
        )

    elif skill_gap is None:

        st.warning(
            "Please complete Skill Gap Analysis before calculating Job Readiness."
        )

    else:

        st.write(
            "This score is an ML-generated portfolio/demo estimate, "
            "not a real hiring decision."
        )

        # ----------------------------------------------------
        # Prepare all values BEFORE the button
        # ----------------------------------------------------

        # Get skill scores from Skill Gap Analysis
        skill_scores = {
            item["skill"].lower(): item.get("current_level", 0)
            for item in skill_gap.get("skills", [])
        }

        # Helper function available throughout this section
        def get_skill(name: str) -> float:
            return float(
                skill_scores.get(name.lower(), 0)
            )

        # Candidate projects
        projects = profile.get(
            "projects",
            [],
        )

        # Candidate certifications
        certifications = profile.get(
            "certifications",
            [],
        )

        # Candidate experience
        experience = profile.get(
            "experience",
            [],
        )

        # Experience months
        # Use an already calculated session value if available.
        experience_months = st.session_state.get(
            "experience_months",
            0,
        )

        # Make sure experience_months is numeric
        try:
            experience_months = float(experience_months)
        except (TypeError, ValueError):
            experience_months = 0

        # ----------------------------------------------------
        # Display current inputs
        # ----------------------------------------------------

        st.markdown("### 📌 Readiness Inputs")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Python",
                f"{get_skill('Python'):.1f}",
            )

            st.metric(
                "Machine Learning",
                f"{get_skill('Machine Learning'):.1f}",
            )

            st.metric(
                "LLM",
                f"{get_skill('LLM'):.1f}",
            )

        with col2:

            st.metric(
                "RAG",
                f"{get_skill('RAG'):.1f}",
            )

            st.metric(
                "Projects",
                len(projects),
            )

            st.metric(
                "Certifications",
                len(certifications),
            )

        st.metric(
            "Experience",
            f"{experience_months:.0f} months",
        )

                # ----------------------------------------------------
        # Calculate Job Readiness
        # ----------------------------------------------------

        if st.button(
            "📈 Calculate Job Readiness",
            type="primary",
        ):

            try:

                score = predict_job_readiness(
                    python=get_skill("Python"),
                    machine_learning=get_skill("Machine Learning"),
                    deep_learning=get_skill("Deep Learning"),
                    llm=get_skill("LLM"),
                    rag=get_skill("RAG"),
                    agentic_ai=get_skill("Agentic AI"),
                    cloud=get_skill("Cloud"),
                    docker=get_skill("Docker"),
                    projects_count=len(projects),
                    certifications_count=len(certifications),
                    experience_months=int(experience_months),
                )

                # Store score in session state so it survives
                # Streamlit reruns.
                st.session_state["job_readiness_score"] = score

                st.success(
                    "Job Readiness Score calculated successfully!"
                )

            except Exception as e:

                st.error(
                    f"Unable to calculate Job Readiness Score: {e}"
                )

        # ----------------------------------------------------
        # Display calculated score
        # ----------------------------------------------------

        # ----------------------------------------------------
        # Display calculated score
        # ----------------------------------------------------

        score = st.session_state.get(
            "job_readiness_score"
        )

        if score is not None:

            try:
                score = float(score)
            except (TypeError, ValueError):
                score = None

        if score is not None:

            st.markdown("---")

            st.subheader("🎯 Job Readiness Result")

            st.metric(
                "Overall Job Readiness Score",
                f"{score:.1f} / 100",
            )

            # Progress bar expects a value between 0 and 1
            progress_value = max(
                0.0,
                min(score / 100.0, 1.0),
            )

            st.progress(
                progress_value
            )

            # ------------------------------------------------
            # Readiness message
            # ------------------------------------------------

            if score >= 80:

                st.success(
                    "🚀 Excellent readiness! "
                    "Your profile is strongly aligned with the target role."
                )

            elif score >= 60:

                st.info(
                    "👍 Good readiness! "
                    "You have a solid foundation, but some skills "
                    "can still be improved."
                )

            elif score >= 40:

                st.warning(
                    "📚 Moderate readiness. "
                    "Focus on the identified skill gaps and build "
                    "more practical projects."
                )

            else:

                st.error(
                    "🎯 Your readiness score is currently low. "
                    "Strengthen your core technical skills, projects, "
                    "and certifications."
                )

            # ------------------------------------------------
            # Score breakdown
            # ------------------------------------------------

            st.markdown("### 📊 Profile Summary")

            summary_col1, summary_col2, summary_col3 = st.columns(3)

            with summary_col1:

                st.metric(
                    "Technical Projects",
                    len(projects),
                )

            with summary_col2:

                st.metric(
                    "Certifications",
                    len(certifications),
                )

            with summary_col3:

                st.metric(
                    "Experience",
                    f"{experience_months:.0f} months",
                )

            st.markdown("### 🧠 Key Skill Scores")

            skill_col1, skill_col2, skill_col3, skill_col4 = st.columns(4)

            with skill_col1:

                st.metric(
                    "Python",
                    f"{get_skill('Python'):.1f}",
                )

            with skill_col2:

                st.metric(
                    "Machine Learning",
                    f"{get_skill('Machine Learning'):.1f}",
                )

            with skill_col3:

                st.metric(
                    "LLM",
                    f"{get_skill('LLM'):.1f}",
                )

            with skill_col4:

                st.metric(
                    "RAG",
                    f"{get_skill('RAG'):.1f}",
                )

# ============================================================
# TAB 5 - RAG LEARNING RECOMMENDATIONS
# ============================================================

with tabs[4]:

    st.subheader("RAG-based Learning Recommendations")

    profile = st.session_state.get("candidate_profile")
    target_role = st.session_state.get("target_role")
    skill_gap = st.session_state.get("skill_gap")

    if profile is None:

        st.info(
            "Please upload and analyze your resume first."
        )

    elif skill_gap is None:

        st.info(
            "Please complete Skill Gap Analysis first."
        )

    else:

        st.write(
            f"🎯 Target Role: **{target_role}**"
        )

        if st.button(
            "📚 Generate Learning Recommendations",
            type="primary",
        ):

            try:

                with st.spinner(
                    "Retrieving relevant learning resources..."
                ):

                    top_gaps = skill_gap.get(
                        "top_gaps",
                        []
                    )

                    gap_names = [
                        item["skill"]
                        for item in top_gaps
                    ]

                    resources = retrieve_learning_resources(
                        gap_names,
                        target_role,
                        top_k=5,
                    )

                st.session_state[
                    "rag_resources"
                ] = resources

                with st.spinner(
                    "Generating personalized learning plan..."
                ):

                    recommendations = (
                        generate_learning_recommendations(
                            target_role,
                            top_gaps,
                            resources,
                        )
                    )

                st.session_state[
                    "learning_recommendations"
                ] = recommendations

                st.success(
                    "Personalized RAG learning plan generated!"
                )

            except Exception as e:

                st.error(
                    f"RAG recommendation failed: {e}"
                )

        resources = st.session_state.get(
            "rag_resources"
        )

        recommendations = st.session_state.get(
            "learning_recommendations"
        )

        if recommendations:

            st.markdown(
                "### 🧠 Personalized Learning Plan"
            )

            st.markdown(
                recommendations
            )

        if resources:

            st.markdown(
                "### 🔎 Retrieved Resources"
            )

            for resource in resources:

                with st.expander(
                    resource["title"]
                ):

                    st.write(
                        f"**Skill:** {resource['skill']}"
                    )

                    st.write(
                        f"**Level:** {resource['level']}"
                    )

                    st.write(
                        resource["description"]
                    )

                    st.write(
                        "**Topics:** "
                        + ", ".join(
                            resource.get(
                                "topics",
                                []
                            )
                        )
                    )

                    st.write(
                        "**Project:** "
                        + resource.get(
                            "project",
                            "N/A"
                        )
                    )

                    st.write(
                        "**Estimated time:** "
                        + str(
                            resource.get(
                                "estimated_hours",
                                "N/A"
                            )
                        )
                        + " hours"
                    )

                    st.write(
                        "Similarity score: "
                        + str(
                            resource.get(
                                "similarity_score",
                                "N/A"
                            )
                        )
                    )
# ============================================================
# TAB 6 - RECOMMENDED PROJECTS
# ============================================================

with tabs[5]:

    st.subheader("🚀 Recommended Projects")

    profile = st.session_state.get(
        "candidate_profile"
    )

    skill_gap = st.session_state.get(
        "skill_gap"
    )

    if profile is None:

        st.info(
            "Please complete Resume Analysis first."
        )

    elif skill_gap is None:

        st.info(
            "Please complete Skill Gap Analysis first."
        )

    else:

        st.write(
            "These projects are selected to strengthen your "
            "skill gaps and improve your readiness for the "
            "selected target role."
        )

        # ----------------------------------------------------
        # Collect missing skills
        # ----------------------------------------------------

        missing_skills = []

        for item in skill_gap.get(
            "skills",
            []
        ):

            gap = item.get(
                "gap",
                0
            )

            skill = item.get(
                "skill",
                ""
            )

            if gap > 0 and skill:

                missing_skills.append(
                    skill
                )

        # ----------------------------------------------------
        # Project recommendation database
        # ----------------------------------------------------

        project_catalog = [

            {
                "title": "🤖 RAG-Powered AI Knowledge Assistant",
                "level": "Intermediate",
                "skills": [
                    "Python",
                    "LLM",
                    "RAG",
                    "LangChain",
                    "FAISS",
                ],
                "description": (
                    "Build an AI assistant that answers questions "
                    "from uploaded PDFs and documents using "
                    "Retrieval-Augmented Generation."
                ),
            },

            {
                "title": "🧠 Agentic AI Career Assistant",
                "level": "Advanced",
                "skills": [
                    "Python",
                    "LLM",
                    "Agentic AI",
                    "LangGraph",
                    "Tool Calling",
                ],
                "description": (
                    "Build an agentic career assistant that can "
                    "analyze a profile, search learning resources, "
                    "create a learning plan, and recommend projects."
                ),
            },

            {
                "title": "👁️ Real-Time Computer Vision Analytics",
                "level": "Intermediate",
                "skills": [
                    "Python",
                    "Machine Learning",
                    "Deep Learning",
                    "OpenCV",
                    "YOLO",
                ],
                "description": (
                    "Build a real-time computer vision application "
                    "for object detection, counting, tracking, "
                    "and basic analytics."
                ),
            },

            {
                "title": "📊 ML Customer Churn Prediction System",
                "level": "Intermediate",
                "skills": [
                    "Python",
                    "Machine Learning",
                    "Pandas",
                    "scikit-learn",
                    "Model Evaluation",
                ],
                "description": (
                    "Train and evaluate a machine learning model "
                    "that predicts customers who may leave a service."
                ),
            },

            {
                "title": "☁️ Cloud AI Prediction API",
                "level": "Intermediate",
                "skills": [
                    "Python",
                    "Machine Learning",
                    "REST API",
                    "Cloud",
                    "Docker",
                ],
                "description": (
                    "Deploy a trained machine learning model as "
                    "an API using Docker and a cloud platform."
                ),
            },

            {
                "title": "🛒 AI Demand Forecasting and Stock Alert System",
                "level": "Advanced",
                "skills": [
                    "Python",
                    "Machine Learning",
                    "Time Series",
                    "Pandas",
                    "Power BI",
                ],
                "description": (
                    "Build a demand forecasting system that predicts "
                    "future product demand and generates stock alerts "
                    "for retailers."
                ),
            },

            {
                "title": "🔐 Blockchain Fraud Detection System",
                "level": "Advanced",
                "skills": [
                    "Python",
                    "Machine Learning",
                    "Blockchain",
                    "Data Analysis",
                ],
                "description": (
                    "Analyze blockchain transaction data and build "
                    "a machine learning system to identify suspicious "
                    "transaction patterns."
                ),
            },

        ]

        # ----------------------------------------------------
        # Score each project against missing skills
        # ----------------------------------------------------

        recommendations = []

        for project in project_catalog:

            matched_skills = []

            for missing_skill in missing_skills:

                missing_lower = (
                    missing_skill.lower()
                )

                for project_skill in project["skills"]:

                    project_lower = (
                        project_skill.lower()
                    )

                    if (
                        missing_lower in project_lower
                        or project_lower in missing_lower
                    ):

                        matched_skills.append(
                            project_skill
                        )

                        break

            # Remove duplicate matches
            matched_skills = list(
                dict.fromkeys(
                    matched_skills
                )
            )

            match_score = len(
                matched_skills
            )

            recommendations.append(
                {
                    "project": project,
                    "matched_skills": matched_skills,
                    "score": match_score,
                }
            )

        # Highest skill-match projects first
        recommendations.sort(
            key=lambda item: item["score"],
            reverse=True,
        )

        # ----------------------------------------------------
        # Display missing skills
        # ----------------------------------------------------

        if missing_skills:

            st.markdown(
                "### 🎯 Skills to Strengthen"
            )

            skill_text = " • ".join(
                missing_skills
            )

            st.info(
                skill_text
            )

        else:

            st.success(
                "🎉 No major skill gaps detected. "
                "Projects below can be used to strengthen "
                "your portfolio further."
            )

        # ----------------------------------------------------
        # Display recommended projects
        # ----------------------------------------------------

        st.markdown(
            "### 💡 Top Recommended Projects"
        )

        displayed = 0

        for recommendation in recommendations:

            project = recommendation["project"]

            matched_skills = recommendation[
                "matched_skills"
            ]

            match_score = recommendation[
                "score"
            ]

            # Show projects with useful skill matches
            if missing_skills and match_score == 0:

                continue

            displayed += 1

            st.markdown(
                f"## {displayed}. {project['title']}"
            )

            col1, col2 = st.columns(
                [3, 1]
            )

            with col1:

                st.write(
                    project["description"]
                )

                st.markdown(
                    "**🛠️ Technologies / Skills**"
                )

                st.write(
                    ", ".join(
                        project["skills"]
                    )
                )

            with col2:

                st.metric(
                    "Skill Matches",
                    match_score,
                )

                st.caption(
                    f"Level: {project['level']}"
                )

            if matched_skills:

                st.success(
                    "Matches your gaps: "
                    + ", ".join(
                        matched_skills
                    )
                )

            else:

                st.caption(
                    "Useful portfolio project "
                    "for your target role."
                )

            st.divider()

            # Limit the UI to top 5 projects
            if displayed >= 5:

                break

        if displayed == 0:

            st.warning(
                "No project matched the current skill gaps. "
                "Try selecting another target role or updating "
                "your skill-gap analysis."
            )
# ============================================================
# TAB 7 - CAREER ROADMAP / AGENTIC PLANNER
# ============================================================

with tabs[6]:

    st.subheader("🧠 Agentic AI Career Planner")

    profile = st.session_state.get(
        "candidate_profile"
    )

    target_role = st.session_state.get(
        "target_role"
    )

    skill_gap = st.session_state.get(
        "skill_gap"
    )

    rag_recommendations = st.session_state.get(
        "learning_recommendations",
        ""
    )

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    if profile is None:

        st.info(
            "Please complete Resume Analysis first."
        )

    elif skill_gap is None:

        st.info(
            "Please complete Skill Gap Analysis first."
        )

    elif not rag_recommendations:

        st.info(
            "Please generate RAG Learning Recommendations first."
        )

    else:

        # ----------------------------------------------------
        # Header
        # ----------------------------------------------------

        st.markdown(
            f"""
            <div style="
                padding: 18px;
                border-radius: 14px;
                border: 1px solid rgba(128,128,128,0.25);
                margin-bottom: 18px;
            ">

                <h3 style="margin-bottom: 8px;">
                    🎯 Target Role
                </h3>

                <h2 style="margin: 0;">
                    {target_role}
                </h2>

                <p style="
                    margin-top: 10px;
                    margin-bottom: 0;
                ">
                    The Agentic AI Career Planner analyzes your
                    candidate profile, skill gaps, and learning
                    recommendations to build a personalized career path.
                </p>

            </div>
            """,
            unsafe_allow_html=True,
        )

        # ----------------------------------------------------
        # Run planner
        # ----------------------------------------------------

        if st.button(
            "🚀 Generate My Career Roadmap",
            type="primary",
        ):

            try:

                with st.spinner(
                    "🤖 Agentic AI is analyzing your career profile..."
                ):

                    initial_state = {
                        "candidate_profile": profile,
                        "skill_gap": skill_gap,
                        "rag_recommendations": rag_recommendations,
                        "target_role": target_role,
                    }

                    result = career_planner_graph.invoke(
                        initial_state
                    )

                st.session_state[
                    "career_planner_decisions"
                ] = result.get(
                    "decisions",
                    {},
                )

                st.session_state[
                    "career_plan"
                ] = result.get(
                    "career_plan",
                    "",
                )

                st.success(
                    "✅ Personalized career roadmap generated successfully!"
                )

            except Exception as e:

                st.error(
                    f"Career planner failed: {e}"
                )

        # ----------------------------------------------------
        # Read stored planner results
        # ----------------------------------------------------

        decisions = st.session_state.get(
            "career_planner_decisions"
        )

        career_plan = st.session_state.get(
            "career_plan"
        )

        # ----------------------------------------------------
        # Agent decisions
        # ----------------------------------------------------

        if decisions:

            st.markdown(
                "### 🤖 Agent Decisions"
            )

            priority_actions = decisions.get(
                "priority_actions",
                [],
            )

            top_skill_gaps = decisions.get(
                "top_skill_gaps",
                [],
            )

            # -----------------------------------------------
            # Priority actions
            # -----------------------------------------------

            if priority_actions:

                st.markdown(
                    "#### 🔥 Priority Actions"
                )

                action_labels = {
                    "learning": "📚 Learning & Skill Development",
                    "project": "🚀 Project Building",
                    "mock_interview": "🎤 Mock Interview Practice",
                    "deployment": "☁️ Deployment / Cloud",
                }

                action_columns = st.columns(
                    min(
                        len(priority_actions),
                        4
                    )
                )

                for index, action in enumerate(
                    priority_actions
                ):

                    label = action_labels.get(
                        action,
                        action,
                    )

                    with action_columns[
                        index % len(action_columns)
                    ]:

                                st.markdown("### 🎯 Target Role")

        st.success(
            f"**{target_role}**"
        )

        st.write(
            "The Agentic AI Career Planner analyzes your "
            "candidate profile, skill gaps, and learning "
            "recommendations to build a personalized career path."
        )
                # -----------------------------------------------
        # Top skill gaps
        # -----------------------------------------------

        if top_skill_gaps:

            st.markdown(
                "#### 🔴 Top Skill Gaps"
            )

            for gap in top_skill_gaps:

                skill_name = gap.get(
                    "skill",
                    "Unknown Skill",
                )

                gap_value = gap.get(
                    "gap",
                    0,
                )

                priority = gap.get(
                    "priority",
                    "Medium",
                )

                gap_col1, gap_col2, gap_col3 = st.columns(
                    [3, 1, 1]
                )

                with gap_col1:

                    st.markdown(
                        f"**{skill_name}**"
                    )

                with gap_col2:

                    st.write(
                        f"{gap_value}% gap"
                    )

                with gap_col3:

                    if str(priority).lower() == "high":

                        st.error(
                            str(priority)
                        )

                    elif str(priority).lower() == "medium":

                        st.warning(
                            str(priority)
                        )

                    else:

                        st.info(
                            str(priority)
                        )

            

        # ----------------------------------------------------
        # Personalized roadmap
        # ----------------------------------------------------

        if career_plan:

            st.markdown(
                "### 🗺️ Personalized Career Roadmap"
            )

            st.markdown(
                """
                <div style="
                    padding: 20px;
                    border-radius: 14px;
                    border: 1px solid rgba(128,128,128,0.25);
                    margin-bottom: 15px;
                ">
                """,
                unsafe_allow_html=True,
            )

            st.markdown(
                career_plan
            )

            st.markdown(
                "</div>",
                unsafe_allow_html=True,
            )

        # ----------------------------------------------------
        # No result yet
        # ----------------------------------------------------

        elif not decisions:

            st.info(
                "Click **Generate My Career Roadmap** to let "
                "the Agentic AI Planner create your personalized plan."
            )
# ============================================================
# TAB 8 - MOCK INTERVIEW
# ============================================================

with tabs[7]:

    st.subheader("🎤 AI Mock Interview")

    profile = st.session_state.get(
        "candidate_profile"
    )

    target_role = st.session_state.get(
        "target_role"
    )

    skill_gap = st.session_state.get(
        "skill_gap"
    )

    if profile is None:

        st.info(
            "Please complete Resume Analysis first."
        )

    elif not target_role:

        st.info(
            "Please select a target role first."
        )

    else:

        st.write(
            f"🎯 **Target Role:** {target_role}"
        )

        st.write(
            "Practice a real interview with an AI interviewer "
            "based on your resume and target role."
        )

        # ----------------------------------------------------
        # Initialize interview session
        # ----------------------------------------------------

        if "mock_interview_question" not in st.session_state:

            st.session_state[
                "mock_interview_question"
            ] = None

        if "mock_interview_history" not in st.session_state:

            st.session_state[
                "mock_interview_history"
            ] = []

        if "mock_interview_started" not in st.session_state:

            st.session_state[
                "mock_interview_started"
            ] = False

        if "mock_interview_feedback" not in st.session_state:

            st.session_state[
                "mock_interview_feedback"
            ] = None

        # ----------------------------------------------------
        # Start interview
        # ----------------------------------------------------

        if not st.session_state["mock_interview_started"]:

            st.markdown(
                "### 🚀 Start Your Interview"
            )

            if st.button(
                "🎤 Start Mock Interview",
                type="primary",
            ):

                try:

                    profile_summary = {
                        "name": profile.get(
                            "name",
                            "",
                        ),
                        "skills": profile.get(
                            "technical_skills",
                            [],
                        ),
                        "projects": profile.get(
                            "projects",
                            [],
                        ),
                        "experience": profile.get(
                            "experience",
                            [],
                        ),
                    }

                    skill_gap_text = ""

                    if skill_gap:

                        for item in skill_gap.get(
                            "skills",
                            [],
                        ):

                            skill_gap_text += (
                                f"- {item.get('skill', '')}: "
                                f"{item.get('gap', 0)}% gap\n"
                            )

                    from utils.llm_client import get_llm

                    llm = get_llm()

                    prompt = f"""
You are a professional AI interviewer.

Conduct a mock interview for this candidate.

Target Role:
{target_role}

Candidate Profile:
{profile_summary}

Skill Gaps:
{skill_gap_text}

Ask ONE interview question only.

Choose an appropriate first question for the candidate.
It can be technical, project-based, or behavioral.

Do not provide the answer.
"""

                    response = llm.invoke(
                        prompt
                    )

                    question = (
                        response.content
                        if hasattr(
                            response,
                            "content",
                        )
                        else str(response)
                    )

                    st.session_state[
                        "mock_interview_question"
                    ] = question.strip()

                    st.session_state[
                        "mock_interview_started"
                    ] = True

                    st.rerun()

                except Exception as e:

                    st.error(
                        f"Unable to start interview: {e}"
                    )

        # ----------------------------------------------------
        # Active interview
        # ----------------------------------------------------

        if st.session_state["mock_interview_started"]:

            question = st.session_state.get(
                "mock_interview_question"
            )

            if question:

                st.markdown(
                    "### ❓ Interview Question"
                )

                st.info(
                    question
                )

                # --------------------------------------------
                # Candidate answer
                # --------------------------------------------

                answer = st.text_area(
                    "Your Answer",
                    height=180,
                    placeholder=(
                        "Type your answer here..."
                    ),
                )

                col1, col2 = st.columns(2)

                with col1:

                    evaluate_answer = st.button(
                        "✅ Evaluate Answer",
                        type="primary",
                    )

                with col2:

                    skip_question = st.button(
                        "⏭️ Skip Question"
                    )

                # --------------------------------------------
                # Evaluate answer
                # --------------------------------------------

                if evaluate_answer:

                    if not answer.strip():

                        st.warning(
                            "Please enter an answer first."
                        )

                    else:

                        try:

                            from utils.llm_client import get_llm

                            llm = get_llm()

                            evaluation_prompt = f"""
You are an expert technical interviewer.

Evaluate this candidate's answer.

Target Role:
{target_role}

Interview Question:
{question}

Candidate Answer:
{answer}

Provide:

Score: X/10

Strengths:
- ...

Weaknesses:
- ...

Improvement:
- ...

Keep the feedback practical and concise.
"""

                            evaluation_response = llm.invoke(
                                evaluation_prompt
                            )

                            feedback = (
                                evaluation_response.content
                                if hasattr(
                                    evaluation_response,
                                    "content",
                                )
                                else str(
                                    evaluation_response
                                )
                            )

                            st.session_state[
                                "mock_interview_feedback"
                            ] = feedback

                            st.session_state[
                                "mock_interview_history"
                            ].append(
                                {
                                    "question": question,
                                    "answer": answer,
                                    "feedback": feedback,
                                }
                            )

                        except Exception as e:

                            st.error(
                                f"Answer evaluation failed: {e}"
                            )

                # --------------------------------------------
                # Display evaluation
                # --------------------------------------------

                feedback = st.session_state.get(
                    "mock_interview_feedback"
                )

                if feedback:

                    st.markdown(
                        "### 📊 AI Evaluation"
                    )

                    st.markdown(
                        feedback
                    )

                    if st.button(
                        "➡️ Next Interview Question",
                        type="primary",
                    ):

                        try:

                            from utils.llm_client import get_llm

                            llm = get_llm()

                            previous_questions = "\n".join(
                                [
                                    item["question"]
                                    for item in st.session_state[
                                        "mock_interview_history"
                                    ]
                                ]
                            )

                            next_prompt = f"""
You are a professional AI interviewer.

Continue the mock interview.

Target Role:
{target_role}

Candidate Profile:
{profile.get(
    "technical_skills",
    []
)}

Previous Questions:
{previous_questions}

Ask ONE new interview question only.

Do not repeat previous questions.
The next question should test a different competency.
"""

                            next_response = llm.invoke(
                                next_prompt
                            )

                            next_question = (
                                next_response.content
                                if hasattr(
                                    next_response,
                                    "content",
                                )
                                else str(
                                    next_response
                                )
                            )

                            st.session_state[
                                "mock_interview_question"
                            ] = next_question.strip()

                            st.session_state[
                                "mock_interview_feedback"
                            ] = None

                            st.rerun()

                        except Exception as e:

                            st.error(
                                f"Unable to generate next question: {e}"
                            )

                # --------------------------------------------
                # Interview history
                # --------------------------------------------

                history = st.session_state.get(
                    "mock_interview_history",
                    [],
                )

                if history:

                    st.markdown(
                        "### 📚 Interview History"
                    )

                    for index, item in enumerate(
                        history,
                        start=1,
                    ):

                        with st.expander(
                            f"Question {index}"
                        ):

                            st.markdown(
                                f"**Question:** {item['question']}"
                            )

                            st.markdown(
                                f"**Your Answer:** {item['answer']}"
                            )

                            st.markdown(
                                "**AI Feedback:**"
                            )

                            st.markdown(
                                item["feedback"]
                            )

        # ----------------------------------------------------
        # Reset interview
        # ----------------------------------------------------

        st.markdown("---")

        if st.button(
            "🔄 Restart Interview"
        ):

            st.session_state[
                "mock_interview_question"
            ] = None

            st.session_state[
                "mock_interview_history"
            ] = []

            st.session_state[
                "mock_interview_started"
            ] = False

            st.session_state[
                "mock_interview_feedback"
            ] = None

            st.rerun()


# ============================================================
# TAB 9 - FINAL REPORT
# ============================================================

with tabs[8]:

    st.subheader("📄 AI Career Growth Final Report")

    profile = st.session_state.get(
        "candidate_profile"
    )

    target_role = st.session_state.get(
        "target_role"
    )

    skill_gap = st.session_state.get(
        "skill_gap"
    )

    readiness_score = st.session_state.get(
        "job_readiness_score"
    )

    career_decisions = st.session_state.get(
        "career_planner_decisions"
    )

    career_plan = st.session_state.get(
        "career_plan"
    )

    interview_history = st.session_state.get(
        "mock_interview_history",
        []
    )

    learning_recommendations = st.session_state.get(
        "learning_recommendations",
        ""
    )

    if profile is None:

        st.info(
            "Please complete Resume Analysis first."
        )

    else:

        # ----------------------------------------------------
        # Candidate Overview
        # ----------------------------------------------------

        st.markdown(
            "## 👤 Candidate Overview"
        )

        name = profile.get(
            "name",
            "Candidate",
        )

        career_summary = profile.get(
            "career_summary",
            "",
        )

        st.markdown(
            f"### {name}"
        )

        if target_role:

            st.write(
                f"🎯 **Target Role:** {target_role}"
            )

        if career_summary:

            st.info(
                career_summary
            )

        # ----------------------------------------------------
        # Profile statistics
        # ----------------------------------------------------

        projects = profile.get(
            "projects",
            []
        )

        certifications = profile.get(
            "certifications",
            []
        )

        technical_skills = profile.get(
            "technical_skills",
            []
        )

        experience = profile.get(
            "experience",
            []
        )

        stat1, stat2, stat3, stat4 = st.columns(4)

        with stat1:

            st.metric(
                "Technical Skills",
                len(technical_skills),
            )

        with stat2:

            st.metric(
                "Projects",
                len(projects),
            )

        with stat3:

            st.metric(
                "Certifications",
                len(certifications),
            )

        with stat4:

            st.metric(
                "Experience",
                len(experience),
            )

        st.markdown("---")

        # ----------------------------------------------------
        # Job Readiness
        # ----------------------------------------------------

        st.markdown(
            "## 📊 Job Readiness"
        )

        if readiness_score is not None:

            try:

                readiness_score = float(
                    readiness_score
                )

                readiness_col1, readiness_col2 = st.columns(
                    [1, 3]
                )

                with readiness_col1:

                    st.metric(
                        "Readiness Score",
                        f"{readiness_score:.1f}/100",
                    )

                with readiness_col2:

                    st.progress(
                        max(
                            0.0,
                            min(
                                readiness_score / 100,
                                1.0,
                            ),
                        )
                    )

                    if readiness_score >= 80:

                        st.success(
                            "Excellent readiness for the target role."
                        )

                    elif readiness_score >= 60:

                        st.info(
                            "Good readiness with some areas to improve."
                        )

                    elif readiness_score >= 40:

                        st.warning(
                            "Moderate readiness. Focus on skill gaps and practical experience."
                        )

                    else:

                        st.error(
                            "More preparation is recommended before applying."
                        )

            except (
                TypeError,
                ValueError,
            ):

                st.info(
                    "Job Readiness Score is not available."
                )

        else:

            st.info(
                "Calculate the Job Readiness Score to include it in this report."
            )

        # ----------------------------------------------------
        # Skill Gap Summary
        # ----------------------------------------------------

        st.markdown(
            "## 🎯 Skill Gap Summary"
        )

        if skill_gap:

            gap_items = skill_gap.get(
                "skills",
                []
            )

            if gap_items:

                for item in gap_items:

                    skill = item.get(
                        "skill",
                        "Unknown",
                    )

                    current = item.get(
                        "current_level",
                        0,
                    )

                    required = item.get(
                        "required_level",
                        0,
                    )

                    gap = item.get(
                        "gap",
                        0,
                    )

                    priority = item.get(
                        "priority",
                        "Medium",
                    )

                    gap_col1, gap_col2, gap_col3, gap_col4 = st.columns(
                        [2, 1, 1, 1]
                    )

                    with gap_col1:

                        st.write(
                            f"**{skill}**"
                        )

                    with gap_col2:

                        st.write(
                            f"Current: {current}"
                        )

                    with gap_col3:

                        st.write(
                            f"Required: {required}"
                        )

                    with gap_col4:

                        if str(priority).lower() == "critical":

                            st.error(
                                f"{gap}% gap"
                            )

                        elif str(priority).lower() == "high":

                            st.warning(
                                f"{gap}% gap"
                            )

                        else:

                            st.info(
                                f"{gap}% gap"
                            )

            else:

                st.info(
                    "No skill gap data available."
                )

        else:

            st.info(
                "Complete Skill Gap Analysis to include this section."
            )

        # ----------------------------------------------------
        # Projects
        # ----------------------------------------------------

        st.markdown(
            "## 🚀 Candidate Projects"
        )

        if projects:

            for project in projects:

                title = project.get(
                    "title",
                    "Project",
                )

                tech = project.get(
                    "tech",
                    "",
                )

                description = project.get(
                    "description",
                    "",
                )

                st.markdown(
                    f"### {title}"
                )

                if tech:

                    st.write(
                        f"🛠️ **Technologies:** {tech}"
                    )

                if description:

                    st.write(
                        description
                    )

        else:

            st.info(
                "No projects found."
            )

        # ----------------------------------------------------
        # Certifications
        # ----------------------------------------------------

        st.markdown(
            "## 📜 Certifications"
        )

        if certifications:

            for certification in certifications:

                st.markdown(
                    f"- {certification}"
                )

        else:

            st.info(
                "No certifications found."
            )

        # ----------------------------------------------------
        # Learning Recommendations
        # ----------------------------------------------------

        st.markdown(
            "## 📚 Learning Recommendations"
        )

        if learning_recommendations:

            st.markdown(
                learning_recommendations
            )

        else:

            st.info(
                "Generate RAG Learning Recommendations to include this section."
            )

        # ----------------------------------------------------
        # Agentic Career Plan
        # ----------------------------------------------------

        st.markdown(
            "## 🧠 Agentic Career Plan"
        )

        if career_decisions:

            priority_actions = career_decisions.get(
                "priority_actions",
                []
            )

            if priority_actions:

                st.markdown(
                    "### 🔥 Priority Actions"
                )

                for action in priority_actions:

                    st.write(
                        f"- {action}"
                    )

            top_skill_gaps = career_decisions.get(
                "top_skill_gaps",
                []
            )

            if top_skill_gaps:

                st.markdown(
                    "### 🔴 Agent-Identified Skill Gaps"
                )

                for gap in top_skill_gaps:

                    st.write(
                        f"- {gap.get('skill', 'Unknown')} "
                        f"— {gap.get('gap', 0)}% gap "
                        f"— {gap.get('priority', 'Medium')}"
                    )

        if career_plan:

            st.markdown(
                "### 🗺️ Personalized Career Roadmap"
            )

            st.markdown(
                career_plan
            )

        else:

            st.info(
                "Generate the Career Roadmap to include the agentic career plan."
            )

        # ----------------------------------------------------
        # Mock Interview
        # ----------------------------------------------------

        st.markdown(
            "## 🎤 Mock Interview Performance"
        )

        if interview_history:

            st.write(
                f"Completed Interview Questions: "
                f"**{len(interview_history)}**"
            )

            for index, item in enumerate(
                interview_history,
                start=1,
            ):

                with st.expander(
                    f"Interview Question {index}"
                ):

                    st.markdown(
                        f"**Question:** {item.get('question', '')}"
                    )

                    st.markdown(
                        f"**Your Answer:** {item.get('answer', '')}"
                    )

                    st.markdown(
                        "**AI Feedback:**"
                    )

                    st.markdown(
                        item.get(
                            "feedback",
                            "",
                        )
                    )

        else:

            st.info(
                "Complete a Mock Interview to include interview performance."
            )

        # ----------------------------------------------------
        # Final Recommendation
        # ----------------------------------------------------

        st.markdown(
            "## 🎯 Final Recommendation"
        )

        if readiness_score is not None:

            try:

                final_score = float(
                    readiness_score
                )

            except (
                TypeError,
                ValueError,
            ):

                final_score = 0

            if final_score >= 80:

                st.success(
                    "🚀 You are strongly positioned for the target role. "
                    "Focus on interview preparation and advanced projects."
                )

            elif final_score >= 60:

                st.info(
                    "👍 You have a good foundation. "
                    "Close the major skill gaps and strengthen your portfolio."
                )

            elif final_score >= 40:

                st.warning(
                    "📚 Continue building technical skills, projects, "
                    "and practical experience before applying broadly."
                )

            else:

                st.warning(
                    "🎯 Focus on your highest-priority skill gaps and "
                    "complete relevant projects before applying."
                )

        else:

            st.info(
                "Calculate Job Readiness to generate the final recommendation."
            )

        # ----------------------------------------------------
        # Report status
        # ----------------------------------------------------

        st.markdown("---")

        st.success(
            "✅ AI Career Growth Navigator report generated from "
            "your current profile and analysis."
        )