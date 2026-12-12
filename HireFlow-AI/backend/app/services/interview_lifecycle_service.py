from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from sqlalchemy.orm import Session

from app.models import (
    InterviewSession,
    InterviewTurn,
    get_current_time,
)

from app.services.interview_turn_service import (
    get_completed_question_bank,
    initialize_fixed_questions,
)

from app.services.interview_runtime_service import (
    ask_next_question,
)


# 1. ALLOWED INTERVIEW STATUSES

ALLOWED_START_STATUSES = {
    "scheduled",
    "preparing",
    "ready",
    "in_progress",
}


# 2. VALIDATE SCHEDULED INTERVIEW TIME

def validate_interview_start_time(interview):

    if interview.scheduled_at is None:
        raise ValueError(
            "Interview schedule is missing."
        )

    timezone_name = interview.timezone or "Asia/Kolkata"

    try:
        interview_timezone = ZoneInfo(timezone_name)

    except ZoneInfoNotFoundError as error:
        raise ValueError(
            f"Invalid interview timezone: {timezone_name}"
        ) from error

    scheduled_at = interview.scheduled_at

    # SQLite may return a naive datetime.
    # Interpret it using the interview timezone.
    if scheduled_at.tzinfo is None:
        scheduled_at = scheduled_at.replace(
            tzinfo=interview_timezone
        )
    else:
        scheduled_at = scheduled_at.astimezone(
            interview_timezone
        )

    current_time = datetime.now(interview_timezone)

    if current_time < scheduled_at:
        raise ValueError(
            "Interview cannot start before its scheduled time. "
            f"Scheduled time: {scheduled_at.isoformat()}"
        )

    return scheduled_at


# 3. SERIALIZE QUESTION FOR DELIVERY

def serialize_interview_question(turn: InterviewTurn):

    # Never expose expected answers, rubrics or evidence
    # through the candidate-facing question delivery payload.
    return {
        "turn_id": turn.id,
        "turn_number": turn.turn_number,
        "question_type": turn.question_type,
        "question": turn.question_text,
        "category": turn.category,
        "difficulty": turn.difficulty,
        "status": turn.status,
    }


# 4. START INTERVIEW

def start_interview(
    db: Session,
    interview_session_id: int,
    question_bank_id: int = None,
):
    """
    Start a scheduled interview and prepare its first question.

    Safe to retry after interruption:
    - Does not create duplicate fixed questions.
    - Does not overwrite existing answers.
    - Does not advance an already active question.
    """

    # 1. Find interview
    interview = db.get(
        InterviewSession,
        interview_session_id,
        with_for_update=True,
    )

    if interview is None:
        raise ValueError("Interview session not found.")

    # 2. Validate interview status
    if interview.status not in ALLOWED_START_STATUSES:
        raise ValueError(
            f"Interview cannot start from status: {interview.status}"
        )

    # 3. Handle repeated start requests
    if interview.status == "in_progress":

        active_turn = (
            db.query(InterviewTurn)
            .filter(
                InterviewTurn.interview_session_id
                == interview_session_id,
                InterviewTurn.status == "asked",
            )
            .order_by(InterviewTurn.turn_number.asc())
            .first()
        )

        if active_turn is not None:
            return {
                "message": "Interview is already in progress.",
                "interview_session_id": interview.id,
                "interview_status": interview.status,
                "current_question": serialize_interview_question(
                    active_turn
                ),
            }

        # Recover a pending question after an interrupted start.
        recovered_turn = ask_next_question(
            db=db,
            interview_session_id=interview_session_id,
        )

        return {
            "message": "Interview resumed successfully.",
            "interview_session_id": interview.id,
            "interview_status": interview.status,
            "current_question": (
                serialize_interview_question(recovered_turn)
                if recovered_turn else None
            ),
        }

    # 4. Verify scheduled time
    scheduled_at = validate_interview_start_time(
        interview
    )

    # 5. Load completed question bank
    question_bank = get_completed_question_bank(
        db=db,
        interview_session_id=interview_session_id,
        question_bank_id=question_bank_id,
    )

    # 6. Initialize fixed questions
    initialize_fixed_questions(
        db=db,
        interview_session_id=interview_session_id,
        question_bank_id=question_bank.id,
    )

    # 7. Change interview status
    interview.status = "in_progress"

    try:
        db.commit()
        db.refresh(interview)

    except Exception:
        db.rollback()
        raise

    # 8. Deliver the first pending question
    first_question = ask_next_question(
        db=db,
        interview_session_id=interview_session_id,
    )

    if first_question is None:
        raise RuntimeError(
            "Interview started, but no question is available."
        )

    return {
        "message": "Interview started successfully.",
        "interview_session_id": interview.id,
        "interview_status": interview.status,
        "question_bank_id": question_bank.id,
        "scheduled_at": scheduled_at.isoformat(),
        "current_question": serialize_interview_question(
            first_question
        ),
    }