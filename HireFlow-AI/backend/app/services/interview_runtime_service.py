from sqlalchemy.orm import Session

from app.models import (
    InterviewSession,
    InterviewTurn,
    get_current_time,
)

from app.services.interview_turn_service import (
    get_next_pending_question,
)


# 1. ALLOWED ANSWER SOURCES

ALLOWED_ANSWER_SOURCES = {
    "text",
    "audio_transcript",
}


# 2. VALIDATE ACTIVE INTERVIEW

def validate_active_interview(
    db: Session,
    interview_session_id: int,
):
    interview = db.get(
        InterviewSession,
        interview_session_id
    )

    if interview is None:
        raise ValueError("Interview session not found.")

    if interview.status != "in_progress":
        raise ValueError(
            "Interview is not currently in progress."
        )

    return interview


# 3. MARK NEXT QUESTION AS ASKED

def ask_next_question(
    db: Session,
    interview_session_id: int,
):
    """
    Return the current asked question or mark the next
    pending question as asked.

    Repeated calls do not create duplicate question turns.
    """

    validate_active_interview(
        db,
        interview_session_id
    )

    turn = get_next_pending_question(
        db,
        interview_session_id
    )

    if turn is None:
        return None

    if turn.status == "asked":
        return turn

    if turn.status != "pending":
        raise ValueError(
            "Next question is not in a valid state."
        )

    turn.status = "asked"
    turn.asked_at = get_current_time()

    try:
        db.commit()
        db.refresh(turn)

        return turn

    except Exception:
        db.rollback()
        raise


# 4. SAVE CANDIDATE ANSWER

def save_candidate_answer(
    db: Session,
    interview_session_id: int,
    turn_id: int,
    candidate_answer: str,
    answer_source: str = "text",
):
    """
    Save the candidate's answer against an asked question.

    Answer sources:
    - text
    - audio_transcript
    """

    validate_active_interview(
        db,
        interview_session_id
    )

    if not isinstance(candidate_answer, str):
        raise ValueError("Candidate answer must be text.")

    candidate_answer = candidate_answer.strip()

    if not candidate_answer:
        raise ValueError("Candidate answer cannot be empty.")

    if len(candidate_answer) > 20000:
        raise ValueError(
            "Candidate answer exceeds the 20000-character limit."
        )

    if answer_source not in ALLOWED_ANSWER_SOURCES:
        raise ValueError("Unsupported answer source.")

    turn = db.get(
        InterviewTurn,
        turn_id
    )

    if turn is None:
        raise ValueError("Interview turn not found.")

    if turn.interview_session_id != interview_session_id:
        raise ValueError(
            "Interview turn does not belong to this interview."
        )

    if turn.status != "asked":
        raise ValueError(
            "Only an asked question can receive an answer."
        )

    if turn.candidate_answer:
        raise ValueError(
            "An answer has already been submitted for this turn."
        )

    turn.candidate_answer = candidate_answer
    turn.answer_source = answer_source
    turn.answered_at = get_current_time()
    turn.status = "answered"

    try:
        db.commit()
        db.refresh(turn)

        return turn

    except Exception:
        db.rollback()
        raise


# 5. GET CURRENT INTERVIEW QUESTION

def get_current_interview_question(
    db: Session,
    interview_session_id: int,
):
    validate_active_interview(
        db,
        interview_session_id
    )

    return get_next_pending_question(
        db,
        interview_session_id
    )


# 6. GET INTERVIEW PROGRESS

def get_interview_progress(
    db: Session,
    interview_session_id: int,
):
    validate_active_interview(
        db,
        interview_session_id
    )

    turns = (
        db.query(InterviewTurn)
        .filter(
            InterviewTurn.interview_session_id
            == interview_session_id
        )
        .all()
    )

    total = len(turns)

    answered = sum(
        turn.status == "answered"
        for turn in turns
    )

    asked = sum(
        turn.status == "asked"
        for turn in turns
    )

    pending = sum(
        turn.status == "pending"
        for turn in turns
    )

    skipped = sum(
        turn.status == "skipped"
        for turn in turns
    )

    return {
        "interview_session_id": interview_session_id,
        "total_questions": total,
        "answered": answered,
        "currently_asked": asked,
        "pending": pending,
        "skipped": skipped,
        "progress_percentage": (
            round(answered / total * 100, 2)
            if total else 0
        ),
    }