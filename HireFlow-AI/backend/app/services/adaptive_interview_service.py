from sqlalchemy.orm import Session

from app.models import (
    InterviewSession,
    InterviewTurn,
    get_current_time,
)

from app.services.interview_runtime_service import (
    validate_active_interview,
    save_candidate_answer,
    ask_next_question,
    get_interview_progress,
)

from app.services.interview_lifecycle_service import (
    serialize_interview_question,
)

from app.services.answer_evaluator import (
    evaluate_candidate_answer,
)

from app.services.dynamic_question_generator import (
    generate_dynamic_follow_up,
)


# 1. CONFIGURATION

MAX_FOLLOWUPS_PER_FIXED_QUESTION = 2


# 2. GET ROOT FIXED QUESTION

def get_root_fixed_question(
    db: Session,
    turn: InterviewTurn,
):
    current = turn
    visited = set()

    while current is not None:

        if current.id in visited:
            raise ValueError("Circular parent question relationship.")

        visited.add(current.id)

        if current.question_type == "fixed":
            return current

        if current.parent_turn_id is None:
            break

        current = db.get(
            InterviewTurn,
            current.parent_turn_id
        )

    raise ValueError(
        "Dynamic question has no valid root fixed question."
    )


# 3. GET FOLLOW-UP HISTORY

def get_followup_history(
    db: Session,
    interview_session_id: int,
    root_turn_id: int,
):
    turns = (
        db.query(InterviewTurn)
        .filter(
            InterviewTurn.interview_session_id
            == interview_session_id
        )
        .order_by(InterviewTurn.turn_number.asc())
        .all()
    )

    turn_map = {
        turn.id: turn
        for turn in turns
    }

    followups = []

    for candidate_turn in turns:

        if candidate_turn.question_type != "dynamic":
            continue

        current = candidate_turn
        visited = set()

        while current.parent_turn_id is not None:

            if current.id in visited:
                raise ValueError(
                    "Circular follow-up relationship detected."
                )

            visited.add(current.id)

            parent = turn_map.get(
                current.parent_turn_id
            )

            if parent is None:
                break

            current = parent

        if current.id == root_turn_id:
            followups.append(candidate_turn)

    return {
        "count": len(followups),
        "questions": [
            turn.question_text
            for turn in followups
        ],
        "turns": followups,
    }


# 4. CHECK EXISTING DYNAMIC FOLLOW-UP

def get_existing_followup(
    db: Session,
    parent_turn_id: int,
):
    return (
        db.query(InterviewTurn)
        .filter(
            InterviewTurn.parent_turn_id
            == parent_turn_id,
            InterviewTurn.question_type
            == "dynamic",
        )
        .order_by(InterviewTurn.turn_number.asc())
        .first()
    )


# 5. MARK DYNAMIC QUESTION AS ASKED

def deliver_dynamic_question(
    db: Session,
    turn: InterviewTurn,
):
    if turn.status == "pending":

        # Do not deliver while another question is active.
        active_turn = (
            db.query(InterviewTurn)
            .filter(
                InterviewTurn.interview_session_id
                == turn.interview_session_id,
                InterviewTurn.status == "asked",
                InterviewTurn.id != turn.id,
            )
            .first()
        )

        if active_turn is not None:
            raise ValueError(
                "Another question is already awaiting an answer."
            )

        turn.status = "asked"
        turn.asked_at = get_current_time()

        try:
            db.commit()
            db.refresh(turn)

        except Exception:
            db.rollback()
            raise

    return turn


# 6. SERIALIZE DYNAMIC DECISION

def build_adaptive_response(
    db: Session,
    turn: InterviewTurn,
    evaluation: dict,
    message: str,
):
    next_question = None

    if turn is not None:
        next_question = serialize_interview_question(
            turn
        )

    return {
        "message": message,
        "evaluation": evaluation,
        "next_question": next_question,
        "progress": get_interview_progress(
            db,
            turn.interview_session_id
            if turn is not None
            else None,
        ) if turn is not None else None,
    }


# 7. PROCESS CANDIDATE ANSWER

def process_candidate_answer(
    db: Session,
    interview_session_id: int,
    turn_id: int,
    candidate_answer: str,
    answer_source: str = "text",
):
    """
    Process one candidate answer.

    Workflow:
    1. Validate active interview and turn.
    2. Save the candidate answer.
    3. Evaluate the answer.
    4. Persist evaluation.
    5. Generate a dynamic follow-up when recommended.
    6. Otherwise deliver the next fixed question.

    A repeated request with the same answer can resume
    evaluation or follow-up generation without duplicating
    an already saved answer or dynamic question.
    """

    # 1. VALIDATE INTERVIEW

    validate_active_interview(
        db,
        interview_session_id
    )

    interview = db.get(
        InterviewSession,
        interview_session_id
    )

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

    if turn.status not in {"asked", "answered"}:
        raise ValueError(
            "This question is not available for answer processing."
        )

    if not isinstance(candidate_answer, str):
        raise ValueError("Candidate answer must be text.")

    candidate_answer = candidate_answer.strip()

    if not candidate_answer:
        raise ValueError("Candidate answer cannot be empty.")

    # 2. SAVE ANSWER OR RESUME PREVIOUS PROCESSING

    if turn.status == "asked":

        turn = save_candidate_answer(
            db=db,
            interview_session_id=interview_session_id,
            turn_id=turn_id,
            candidate_answer=candidate_answer,
            answer_source=answer_source,
        )

    else:
        # Answer was already saved. Allow only the same answer
        # to resume a previously interrupted evaluation workflow.
        if turn.candidate_answer != candidate_answer:
            raise ValueError(
                "A different answer was already saved for this turn."
            )

    # 3. REUSE SAVED EVALUATION WHEN AVAILABLE

    evaluation = turn.evaluation

    if (
        not isinstance(evaluation, dict)
        or "score" not in evaluation
        or "follow_up_recommended" not in evaluation
    ):

        if not turn.expected_answer:
            raise ValueError(
                "Reference answer is missing for this question."
            )

        rubric = turn.evaluation_rubric

        if not isinstance(rubric, list) or not rubric:
            raise ValueError(
                "Evaluation rubric is missing for this question."
            )

        # 4. EVALUATE CANDIDATE ANSWER

        evaluation = evaluate_candidate_answer(
            question_text=turn.question_text,
            expected_answer=turn.expected_answer,
            evaluation_rubric=rubric,
            candidate_answer=turn.candidate_answer,
            source_evidence=turn.source_evidence or [],
        )

        # Save evaluation before generating follow-ups.
        turn.evaluation = evaluation

        try:
            db.commit()
            db.refresh(turn)

        except Exception:
            db.rollback()
            raise

    # 5. CHECK EXISTING FOLLOW-UP

    existing_followup = get_existing_followup(
        db,
        turn.id
    )

    if existing_followup is not None:

        if existing_followup.status in {"pending", "asked"}:

            delivered = deliver_dynamic_question(
                db,
                existing_followup
            )

            return {
                "message": "Existing dynamic question recovered.",
                "evaluation": evaluation,
                "next_question": serialize_interview_question(
                    delivered
                ),
                "progress": get_interview_progress(
                    db,
                    interview_session_id
                ),
            }

        # This turn's follow-up has already been answered.
        # Do not generate a duplicate.
        if existing_followup.status in {"answered", "skipped"}:
            next_turn = ask_next_question(
                db,
                interview_session_id
            )

            return {
                "message": "Previous follow-up already processed.",
                "evaluation": evaluation,
                "next_question": (
                    serialize_interview_question(next_turn)
                    if next_turn else None
                ),
                "progress": get_interview_progress(
                    db,
                    interview_session_id
                ),
            }

    # 6. NO FOLLOW-UP REQUIRED

    if not evaluation.get("follow_up_recommended", False):

        next_turn = ask_next_question(
            db,
            interview_session_id
        )

        return {
            "message": "Answer evaluated. Moving to the next question.",
            "evaluation": evaluation,
            "next_question": (
                serialize_interview_question(next_turn)
                if next_turn else None
            ),
            "progress": get_interview_progress(
                db,
                interview_session_id
            ),
        }

    # 7. FIND ROOT FIXED QUESTION

    root_turn = get_root_fixed_question(
        db,
        turn
    )

    history = get_followup_history(
        db,
        interview_session_id,
        root_turn.id,
    )

    if history["count"] >= MAX_FOLLOWUPS_PER_FIXED_QUESTION:

        next_turn = ask_next_question(
            db,
            interview_session_id
        )

        return {
            "message": "Follow-up limit reached. Moving to next question.",
            "evaluation": evaluation,
            "next_question": (
                serialize_interview_question(next_turn)
                if next_turn else None
            ),
            "progress": get_interview_progress(
                db,
                interview_session_id
            ),
        }

    # 8. GENERATE DYNAMIC FOLLOW-UP

    followup_result = generate_dynamic_follow_up(
        question_text=turn.question_text,
        expected_answer=turn.expected_answer,
        evaluation_rubric=turn.evaluation_rubric,
        candidate_answer=turn.candidate_answer,
        evaluation=evaluation,
        source_evidence=turn.source_evidence or [],
        previous_followups=history["questions"],
        follow_up_count=history["count"],
    )

    if not followup_result["should_generate"]:

        next_turn = ask_next_question(
            db,
            interview_session_id
        )

        return {
            "message": "No suitable follow-up generated. Moving forward.",
            "evaluation": evaluation,
            "next_question": (
                serialize_interview_question(next_turn)
                if next_turn else None
            ),
            "progress": get_interview_progress(
                db,
                interview_session_id
            ),
        }

    # 9. CREATE DYNAMIC TURN

    question = followup_result["question"]

    max_turn_number = (
        db.query(InterviewTurn.turn_number)
        .filter(
            InterviewTurn.interview_session_id
            == interview_session_id
        )
        .order_by(
            InterviewTurn.turn_number.desc()
        )
        .first()
    )

    next_turn_number = (
        max_turn_number[0] + 1
        if max_turn_number else 1
    )

    dynamic_turn = InterviewTurn(
        interview_session_id=interview_session_id,
        question_bank_id=turn.question_bank_id,
        turn_number=next_turn_number,
        question_type="dynamic",
        parent_turn_id=turn.id,
        source_question_id=turn.source_question_id,
        category=question["category"],
        difficulty=question["difficulty"],
        question_text=question["question_text"],
        expected_answer=question["expected_answer"],
        evaluation_rubric=question["evaluation_rubric"],
        source_evidence=question["source_evidence"],
        dynamic_reason=followup_result["reason"],
        candidate_answer=None,
        answer_source=None,
        evaluation={},
        status="pending",
    )

    try:
        db.add(dynamic_turn)
        db.flush()

        # Mark as asked in the same transaction.
        dynamic_turn.status = "asked"
        dynamic_turn.asked_at = get_current_time()

        db.commit()
        db.refresh(dynamic_turn)

    except Exception:
        db.rollback()
        raise

    # 10. RETURN NEXT QUESTION

    return {
        "message": "Adaptive follow-up generated successfully.",
        "evaluation": evaluation,
        "next_question": serialize_interview_question(
            dynamic_turn
        ),
        "progress": get_interview_progress(
            db,
            interview_session_id
        ),
    }