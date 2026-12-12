import json

from sqlalchemy.orm import Session

from app.models import (
    InterviewSession,
    InterviewQuestionBank,
    get_current_time
)


# 1. VALIDATE QUESTION BANK

def validate_question_bank(question_bank):

    if not isinstance(question_bank, dict):
        raise ValueError("Question bank must be a dictionary.")

    questions = question_bank.get("questions")

    if not isinstance(questions, list) or not questions:
        raise ValueError("Question bank must contain questions.")

    if not all(isinstance(q, dict) for q in questions):
        raise ValueError("Every question must be a dictionary.")

    try:
        json.dumps(question_bank, ensure_ascii=False)

    except (TypeError, ValueError) as error:
        raise ValueError(
            "Question bank contains non-JSON-serializable data."
        ) from error

    return True


# 2. CREATE QUESTION BANK RECORD

def create_question_bank_record(
    db: Session,
    interview_session_id: int,
    job_title: str,
    job_description_snapshot: str,
    required_skills: list,
    project_repository: str = None
):

    interview = db.get(
        InterviewSession,
        interview_session_id
    )

    if interview is None:
        raise ValueError("Interview session not found.")

    if not job_title or not job_title.strip():
        raise ValueError("Job title is required.")

    if not job_description_snapshot or not job_description_snapshot.strip():
        raise ValueError("Job description is required.")

    if not isinstance(required_skills, list):
        raise ValueError("Required skills must be a list.")

    record = InterviewQuestionBank(
        interview_session_id=interview_session_id,
        job_title=job_title.strip(),
        job_description_snapshot=job_description_snapshot,
        required_skills=required_skills,
        project_repository=project_repository,
        question_bank={},
        generation_status="pending"
    )

    try:
        db.add(record)
        db.commit()
        db.refresh(record)

        return record

    except Exception:
        db.rollback()
        raise


# 3. COMPLETE QUESTION BANK GENERATION

def complete_question_bank_record(
    db: Session,
    question_bank_id: int,
    question_bank: dict
):

    validate_question_bank(question_bank)

    record = db.get(
        InterviewQuestionBank,
        question_bank_id
    )

    if record is None:
        raise ValueError("Question bank record not found.")

    if record.generation_status == "completed":
        raise ValueError("Question bank is already completed.")

    record.question_bank = question_bank
    record.generation_status = "completed"
    record.generation_error = None
    record.completed_at = get_current_time()

    try:
        db.commit()
        db.refresh(record)

        return record

    except Exception:
        db.rollback()
        raise


# 4. RECORD GENERATION FAILURE

def fail_question_bank_record(
    db: Session,
    question_bank_id: int,
    error: Exception
):

    record = db.get(
        InterviewQuestionBank,
        question_bank_id
    )

    if record is None:
        raise ValueError("Question bank record not found.")

    if record.generation_status == "completed":
        raise ValueError(
            "Cannot mark a completed question bank as failed."
        )

    record.generation_status = "failed"
    record.generation_error = (
        f"{type(error).__name__}: {str(error)}"
    )[:4000]

    try:
        db.commit()
        db.refresh(record)

        return record

    except Exception:
        db.rollback()
        raise


# 5. GET QUESTION BANK BY ID

def get_question_bank_record(
    db: Session,
    question_bank_id: int
):

    return db.get(
        InterviewQuestionBank,
        question_bank_id
    )


# 6. GET ALL QUESTION BANKS FOR AN INTERVIEW

def get_interview_question_banks(
    db: Session,
    interview_session_id: int
):

    return (
        db.query(InterviewQuestionBank)
        .filter(
            InterviewQuestionBank.interview_session_id
            == interview_session_id
        )
        .order_by(
            InterviewQuestionBank.created_at.desc(),
            InterviewQuestionBank.id.desc()
        )
        .all()
    )


# 7. GET LATEST QUESTION BANK

def get_latest_question_bank(
    db: Session,
    interview_session_id: int
):

    return (
        db.query(InterviewQuestionBank)
        .filter(
            InterviewQuestionBank.interview_session_id
            == interview_session_id
        )
        .order_by(
            InterviewQuestionBank.created_at.desc(),
            InterviewQuestionBank.id.desc()
        )
        .first()
    )