from sqlalchemy.orm import Session

from app.models import (
    InterviewSession,
    InterviewQuestionBank,
    InterviewTurn,
    get_current_time,
)


# 1. ALLOWED INTERVIEW STATUSES

ALLOWED_START_STATUSES = {
    "scheduled",
    "preparing",
    "ready",
    "in_progress",
}


# 2. GET COMPLETED QUESTION BANK

def get_completed_question_bank(
    db: Session,
    interview_session_id: int,
    question_bank_id: int = None,
):
    if question_bank_id is not None:
        record = db.get(
            InterviewQuestionBank,
            question_bank_id
        )

        if record is None:
            raise ValueError("Question bank not found.")

        if record.interview_session_id != interview_session_id:
            raise ValueError(
                "Question bank does not belong to this interview."
            )

    else:
        record = (
            db.query(InterviewQuestionBank)
            .filter(
                InterviewQuestionBank.interview_session_id
                == interview_session_id,
                InterviewQuestionBank.generation_status
                == "completed",
            )
            .order_by(
                InterviewQuestionBank.completed_at.desc(),
                InterviewQuestionBank.id.desc()
            )
            .first()
        )

    if record is None:
        raise ValueError(
            "No completed question bank found for this interview."
        )

    if record.generation_status != "completed":
        raise ValueError(
            "Question bank generation is not completed."
        )

    return record


# 3. VALIDATE FIXED QUESTIONS

def validate_fixed_questions(question_bank):

    if not isinstance(question_bank, dict):
        raise ValueError("Invalid question bank data.")

    questions = question_bank.get("questions")

    if not isinstance(questions, list) or not questions:
        raise ValueError("Question bank contains no questions.")

    seen_ids = set()

    for question in questions:
        if not isinstance(question, dict):
            raise ValueError("Invalid question entry.")

        question_id = question.get("question_id")
        question_text = question.get("question")

        if not isinstance(question_id, str) or not question_id.strip():
            raise ValueError("Question ID is missing.")

        if question_id in seen_ids:
            raise ValueError(
                f"Duplicate question ID: {question_id}"
            )

        seen_ids.add(question_id)

        if not isinstance(question_text, str) or not question_text.strip():
            raise ValueError(
                f"Question text is missing for {question_id}."
            )

        rubric = question.get("evaluation_rubric", [])

        if not isinstance(rubric, list):
            raise ValueError(
                f"Invalid evaluation rubric for {question_id}."
            )

    return questions


# 4. INITIALIZE FIXED QUESTIONS

def initialize_fixed_questions(
    db: Session,
    interview_session_id: int,
    question_bank_id: int = None,
):
    """
    Initialize the fixed question sequence for an interview.

    Idempotent:
    Calling this again with the same completed question bank
    returns the existing turns without creating duplicates.
    """

    interview = db.get(
        InterviewSession,
        interview_session_id
    )

    if interview is None:
        raise ValueError("Interview session not found.")

    if interview.status not in ALLOWED_START_STATUSES:
        raise ValueError(
            f"Cannot initialize questions when interview "
            f"status is '{interview.status}'."
        )

    record = get_completed_question_bank(
        db=db,
        interview_session_id=interview_session_id,
        question_bank_id=question_bank_id,
    )

    questions = validate_fixed_questions(
        record.question_bank
    )

    # Check existing turns before creating new ones.
    existing_turns = (
        db.query(InterviewTurn)
        .filter(
            InterviewTurn.interview_session_id
            == interview_session_id
        )
        .order_by(InterviewTurn.turn_number.asc())
        .all()
    )

    if existing_turns:

        existing_bank_ids = {
            turn.question_bank_id
            for turn in existing_turns
        }

        if existing_bank_ids != {record.id}:
            raise ValueError(
                "Interview already contains turns from another "
                "question bank. Manual review is required."
            )

        existing_fixed = [
            turn for turn in existing_turns
            if turn.question_type == "fixed"
        ]

        existing_ids = [
            turn.source_question_id
            for turn in existing_fixed
        ]

        expected_ids = [
            question["question_id"]
            for question in questions
        ]

        if existing_ids != expected_ids:
            raise ValueError(
                "Existing fixed questions do not match the "
                "selected question bank. Manual review is required."
            )

        # Same question bank: do not create duplicates.
        return existing_turns

    # Prepare all fixed turns in their original order.
    new_turns = []

    for index, question in enumerate(questions, start=1):

        turn = InterviewTurn(
            interview_session_id=interview_session_id,
            question_bank_id=record.id,
            turn_number=index,
            question_type="fixed",
            parent_turn_id=None,
            source_question_id=question["question_id"],
            category=question.get("category"),
            difficulty=question.get("difficulty"),
            question_text=question["question"].strip(),
            expected_answer=question.get("expected_answer"),
            evaluation_rubric=question.get(
                "evaluation_rubric",
                []
            ),
            source_evidence=question.get(
                "source_evidence",
                []
            ),
            dynamic_reason=None,
            candidate_answer=None,
            answer_source=None,
            evaluation={},
            status="pending",
        )

        new_turns.append(turn)

    # Save all turns together.
    try:
        db.add_all(new_turns)
        db.commit()

        for turn in new_turns:
            db.refresh(turn)

        return new_turns

    except Exception:
        db.rollback()
        raise


# 5. GET ALL INTERVIEW TURNS

def get_interview_turns(
    db: Session,
    interview_session_id: int,
):
    interview = db.get(
        InterviewSession,
        interview_session_id
    )

    if interview is None:
        raise ValueError("Interview session not found.")

    return (
        db.query(InterviewTurn)
        .filter(
            InterviewTurn.interview_session_id
            == interview_session_id
        )
        .order_by(
            InterviewTurn.turn_number.asc()
        )
        .all()
    )


# 6. GET NEXT PENDING QUESTION

def get_next_pending_question(
    db: Session,
    interview_session_id: int,
):
    turns = get_interview_turns(
        db,
        interview_session_id
    )

    # Do not ask another question while one is awaiting an answer.
    active_turns = [
        turn for turn in turns
        if turn.status == "asked"
    ]

    if active_turns:
        return active_turns[0]

    for turn in turns:
        if turn.status == "pending":
            return turn

    return None