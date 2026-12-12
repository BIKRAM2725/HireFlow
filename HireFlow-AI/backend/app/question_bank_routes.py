from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import InterviewSession
from app.services.question_bank_service import (
    get_question_bank_record,
    get_interview_question_banks,
    get_latest_question_bank,
)


# 1. ROUTER CONFIGURATION

router = APIRouter(
    tags=["Question Banks"]
)


# 2. SERIALIZE QUESTION BANK

def serialize_question_bank(record):

    return {
        "id": record.id,
        "interview_session_id": record.interview_session_id,
        "job_title": record.job_title,
        "job_description_snapshot": record.job_description_snapshot,
        "required_skills": record.required_skills,
        "project_repository": record.project_repository,
        "question_bank": record.question_bank,
        "generation_status": record.generation_status,
        "generation_error": record.generation_error,
        "created_at": (
            record.created_at.isoformat()
            if record.created_at else None
        ),
        "updated_at": (
            record.updated_at.isoformat()
            if record.updated_at else None
        ),
        "completed_at": (
            record.completed_at.isoformat()
            if record.completed_at else None
        ),
    }


# 3. GET ALL QUESTION BANK VERSIONS

@router.get(
    "/api/interviews/{interview_session_id}/question-banks"
)
def get_question_banks(
    interview_session_id: int,
    db: Session = Depends(get_db)
):

    interview = db.get(
        InterviewSession,
        interview_session_id
    )

    if interview is None:
        raise HTTPException(
            status_code=404,
            detail="Interview session not found."
        )

    records = get_interview_question_banks(
        db,
        interview_session_id
    )

    return {
        "interview_session_id": interview_session_id,
        "total_versions": len(records),
        "question_banks": [
            serialize_question_bank(record)
            for record in records
        ]
    }


# 4. GET LATEST QUESTION BANK

@router.get(
    "/api/interviews/{interview_session_id}/question-banks/latest"
)
def get_latest_interview_question_bank(
    interview_session_id: int,
    db: Session = Depends(get_db)
):

    interview = db.get(
        InterviewSession,
        interview_session_id
    )

    if interview is None:
        raise HTTPException(
            status_code=404,
            detail="Interview session not found."
        )

    record = get_latest_question_bank(
        db,
        interview_session_id
    )

    if record is None:
        raise HTTPException(
            status_code=404,
            detail="No question bank found for this interview."
        )

    return serialize_question_bank(record)


# 5. GET QUESTION BANK BY ID

@router.get(
    "/api/question-banks/{question_bank_id}"
)
def get_question_bank(
    question_bank_id: int,
    db: Session = Depends(get_db)
):

    record = get_question_bank_record(
        db,
        question_bank_id
    )

    if record is None:
        raise HTTPException(
            status_code=404,
            detail="Question bank not found."
        )

    return serialize_question_bank(record)