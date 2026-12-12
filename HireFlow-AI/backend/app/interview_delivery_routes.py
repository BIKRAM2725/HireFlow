
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import InterviewEvent

from app.services.interview_lifecycle_service import start_interview
from app.services.adaptive_interview_service import process_candidate_answer
from app.services.interview_event_service import create_interview_event


router = APIRouter()


# 1. REQUEST SCHEMA

class CandidateAnswerRequest(BaseModel):
    turn_id: int = Field(gt=0)
    candidate_answer: str = Field(min_length=1, max_length=20000)
    answer_source: str = Field(default="text", max_length=32)


# 2. CHECK EXISTING EVENT

def get_existing_event(
    db: Session,
    interview_session_id: int,
    event_type: str,
    audience: str,
    turn_id: int,
):
    events = db.query(InterviewEvent).filter(
        InterviewEvent.interview_session_id == interview_session_id,
        InterviewEvent.event_type == event_type,
        InterviewEvent.audience == audience
    ).all()

    for event in events:
        payload = event.payload

        if isinstance(payload, dict) and payload.get("turn_id") == turn_id:
            return event

    return None


# 3. CREATE EVENT ONCE

def publish_event_once(
    db: Session,
    interview_session_id: int,
    event_type: str,
    audience: str,
    payload: dict,
):
    existing_event = get_existing_event(
        db=db,
        interview_session_id=interview_session_id,
        event_type=event_type,
        audience=audience,
        turn_id=payload["turn_id"]
    )

    if existing_event is not None:
        return existing_event

    return create_interview_event(
        db=db,
        interview_session_id=interview_session_id,
        event_type=event_type,
        payload=payload,
        audience=audience
    )


# 4. PUBLISH CANDIDATE QUESTION

def publish_candidate_question(
    db: Session,
    interview_session_id: int,
    question: dict,
):
    if not isinstance(question, dict):
        return None

    required_fields = {"turn_id", "question_type", "question"}

    if not required_fields.issubset(question.keys()):
        raise ValueError("Invalid candidate question payload.")

    # Only allow candidate-safe fields.
    safe_payload = {
        "turn_id": question["turn_id"],
        "turn_number": question.get("turn_number"),
        "question_type": question["question_type"],
        "question": question["question"],
        "category": question.get("category"),
        "difficulty": question.get("difficulty"),
    }

    event_type = (
        "dynamic_question_ready"
        if question["question_type"] == "dynamic"
        else "question_ready"
    )

    return publish_event_once(
        db=db,
        interview_session_id=interview_session_id,
        event_type=event_type,
        audience="candidate",
        payload=safe_payload
    )


# 5. PUBLISH PRIVATE EVALUATION

def publish_interviewer_evaluation(
    db: Session,
    interview_session_id: int,
    turn_id: int,
    evaluation: dict,
):
    if not isinstance(evaluation, dict):
        return None

    return publish_event_once(
        db=db,
        interview_session_id=interview_session_id,
        event_type="evaluation_completed",
        audience="interviewer",
        payload={
            "turn_id": turn_id,
            "evaluation": evaluation
        }
    )


# 6. START INTERVIEW API

@router.post("/api/v1/interviews/{interview_session_id}/start")
def start_interview_api(
    interview_session_id: int,
    question_bank_id: int | None = None,
    db: Session = Depends(get_db)
):
    try:
        result = start_interview(
            db=db,
            interview_session_id=interview_session_id,
            question_bank_id=question_bank_id
        )

    except ValueError as exc:
        message = str(exc)

        status_code = 404 if "not found" in message.lower() else 409

        raise HTTPException(
            status_code=status_code,
            detail=message
        )

    except RuntimeError as exc:
        raise HTTPException(
            status_code=409,
            detail=str(exc)
        )

    question = result.get("current_question")

    if question is None:
        raise HTTPException(
            status_code=409,
            detail="No current interview question is available."
        )

    event = publish_candidate_question(
        db=db,
        interview_session_id=interview_session_id,
        question=question
    )

    return {
        "message": result["message"],
        "interview_session_id": interview_session_id,
        "interview_status": result["interview_status"],
        "current_turn_id": question["turn_id"],
        "delivery": "SSE",
        "event_id": event.id
    }


# 7. SUBMIT CANDIDATE ANSWER API

@router.post("/api/v1/interviews/{interview_session_id}/answers")
def submit_candidate_answer(
    interview_session_id: int,
    request: CandidateAnswerRequest,
    db: Session = Depends(get_db)
):
    try:
        result = process_candidate_answer(
            db=db,
            interview_session_id=interview_session_id,
            turn_id=request.turn_id,
            candidate_answer=request.candidate_answer,
            answer_source=request.answer_source
        )

    except ValueError as exc:
        message = str(exc)

        status_code = 404 if "not found" in message.lower() else 409

        raise HTTPException(
            status_code=status_code,
            detail=message
        )

    # Evaluation is stored for the interviewer only.
    publish_interviewer_evaluation(
        db=db,
        interview_session_id=interview_session_id,
        turn_id=request.turn_id,
        evaluation=result.get("evaluation")
    )

    # Deliver the next fixed or dynamic question through SSE.
    next_question = result.get("next_question")

    event = None

    if next_question is not None:
        event = publish_candidate_question(
            db=db,
            interview_session_id=interview_session_id,
            question=next_question
        )

    # Do not return evaluation, expected answers or rubrics
    # to the candidate-facing API response.
    return {
        "message": result["message"],
        "interview_session_id": interview_session_id,
        "submitted_turn_id": request.turn_id,
        "next_turn_id": (
            next_question["turn_id"]
            if next_question else None
        ),
        "next_question_delivery": (
            "SSE" if event is not None else None
        ),
        "event_id": event.id if event is not None else None
    }
