from sqlalchemy.orm import Session

from app.models import InterviewSession

from app.services.question_generator import (
    generate_candidate_questions
)

from app.services.question_bank_service import (
    create_question_bank_record,
    complete_question_bank_record,
    fail_question_bank_record,
)


# 1. CONFIGURATION

DEFAULT_QUESTION_COUNT = 8


# 2. NORMALIZE REQUIRED SKILLS

def normalize_required_skills(value):

    if isinstance(value, list):
        return [
            item.strip()
            for item in value
            if isinstance(item, str) and item.strip()
        ]

    if not isinstance(value, str) or not value.strip():
        return []

    import json

    try:
        parsed = json.loads(value)

        if isinstance(parsed, list):
            return [
                item.strip()
                for item in parsed
                if isinstance(item, str) and item.strip()
            ]

    except json.JSONDecodeError:
        pass

    return [
        skill.strip()
        for skill in value.replace("\n", ",").replace(";", ",").split(",")
        if skill.strip()
    ]


# 3. EXTRACT REPOSITORY URL

def extract_repository_url(project_analysis):

    if not isinstance(project_analysis, dict):
        return None

    repository = project_analysis.get("repository")

    if isinstance(repository, str):
        return repository

    if isinstance(repository, dict):
        for field in ("html_url", "repository_url", "url"):
            value = repository.get(field)

            if isinstance(value, str) and value.strip():
                return value.strip()

    repository_url = project_analysis.get("repository_url")

    if isinstance(repository_url, str):
        return repository_url.strip() or None

    return None


# 4. GENERATE AND SAVE QUESTION BANK

def generate_and_save_question_bank(
    db: Session,
    interview_session_id: int,
    project_analysis: dict,
    question_count: int = DEFAULT_QUESTION_COUNT,
):
    interview = db.get(
        InterviewSession,
        interview_session_id
    )

    if interview is None:
        raise ValueError("Interview session not found.")

    if interview.job is None:
        raise ValueError("Job position not found for this interview.")

    job = interview.job

    if not job.description or not job.description.strip():
        raise ValueError("Job description is missing.")

    if not isinstance(project_analysis, dict):
        raise ValueError("Project analysis must be a dictionary.")

    required_skills = normalize_required_skills(
        job.required_skills
    )

    repository_url = extract_repository_url(
        project_analysis
    )

    # Create a pending record before calling the LLM.
    record = create_question_bank_record(
        db=db,
        interview_session_id=interview.id,
        job_title=job.title,
        job_description_snapshot=job.description,
        required_skills=required_skills,
        project_repository=repository_url,
    )

    try:
        # Generate candidate-specific questions.
        question_bank = generate_candidate_questions(
            job_description=job.description,
            project_analysis=project_analysis,
            job_title=job.title,
            required_skills=required_skills,
            question_count=question_count,
        )

        # Persist completed question bank.
        completed_record = complete_question_bank_record(
            db=db,
            question_bank_id=record.id,
            question_bank=question_bank,
        )

        return completed_record

    except Exception as generation_error:

        db.rollback()

        # Preserve failure status and diagnostics.
        try:
            current_record = db.get(
                type(record),
                record.id
            )

            if (
                current_record is not None
                and current_record.generation_status != "completed"
            ):
                fail_question_bank_record(
                    db=db,
                    question_bank_id=record.id,
                    error=generation_error,
                )

        except Exception as persistence_error:
            db.rollback()

            raise RuntimeError(
                "Question generation failed and its failure status "
                f"could not be persisted. Question Bank ID: {record.id}. "
                f"Persistence error: {persistence_error}"
            ) from persistence_error

        raise RuntimeError(
            "Question generation failed. "
            f"Question Bank ID: {record.id}. "
            "The failure status has been recorded."
        ) from generation_error