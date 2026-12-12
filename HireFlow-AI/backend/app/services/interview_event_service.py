import json

from sqlalchemy.orm import Session

from app.models import (
    InterviewSession,
    InterviewEvent,
)


# 1. CONFIGURATION

ALLOWED_AUDIENCES = {
    "candidate",
    "interviewer",
    "system",
}

DEFAULT_EVENT_LIMIT = 50
MAX_EVENT_LIMIT = 100
MAX_EVENT_PAYLOAD_BYTES = 64000


# 2. VALIDATE EVENT INPUT

def validate_event_input(
    event_type: str,
    audience: str,
    payload: dict,
):
    if not isinstance(event_type, str) or not event_type.strip():
        raise ValueError("Event type is required.")

    event_type = event_type.strip()

    if len(event_type) > 100:
        raise ValueError("Event type exceeds 100 characters.")

    if not isinstance(audience, str) or audience not in ALLOWED_AUDIENCES:
        raise ValueError("Invalid event audience.")

    if not isinstance(payload, dict):
        raise ValueError("Event payload must be a dictionary.")

    try:
        serialized = json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Event payload must contain valid JSON data."
        ) from error

    if len(serialized.encode("utf-8")) > MAX_EVENT_PAYLOAD_BYTES:
        raise ValueError("Event payload exceeds the size limit.")

    return event_type, payload


# 3. SERIALIZE EVENT

def serialize_event(event: InterviewEvent):
    return {
        "id": event.id,
        "interview_session_id": event.interview_session_id,
        "event_type": event.event_type,
        "audience": event.audience,
        "payload": event.payload,
        "created_at": (
            event.created_at.isoformat()
            if event.created_at else None
        ),
    }


# 4. CREATE AND SAVE INTERVIEW EVENT

def create_interview_event(
    db: Session,
    interview_session_id: int,
    event_type: str,
    payload: dict,
    audience: str = "candidate",
):
    """
    Save one persistent interview event.

    Each event receives a database-generated integer ID.
    This ID is used as the SSE reconnection cursor.
    """

    validate_event_input(
        event_type,
        audience,
        payload,
    )

    interview = db.get(
        InterviewSession,
        interview_session_id
    )

    if interview is None:
        raise ValueError("Interview session not found.")

    event = InterviewEvent(
        interview_session_id=interview_session_id,
        event_type=event_type,
        audience=audience,
        payload=payload,
    )

    try:
        db.add(event)
        db.commit()
        db.refresh(event)

        return event

    except Exception:
        db.rollback()
        raise


# 5. VALIDATE EVENT CURSOR

def validate_event_cursor(last_event_id: int):

    if type(last_event_id) is not int:
        raise ValueError("Last event ID must be an integer.")

    if last_event_id < 0:
        raise ValueError("Last event ID cannot be negative.")

    return last_event_id


# 6. GET EVENTS AFTER A CURSOR

def get_interview_events_after(
    db: Session,
    interview_session_id: int,
    last_event_id: int = 0,
    audience: str = "candidate",
    limit: int = DEFAULT_EVENT_LIMIT,
):
    """
    Retrieve events after a given cursor.

    Only events belonging to the requested audience are returned.
    Results are ordered by ascending event ID.

    The extra row determines whether more events are available.
    """

    last_event_id = validate_event_cursor(last_event_id)

    if audience not in ALLOWED_AUDIENCES:
        raise ValueError("Invalid event audience.")

    if type(limit) is not int or not 1 <= limit <= MAX_EVENT_LIMIT:
        raise ValueError(
            f"Event limit must be between 1 and {MAX_EVENT_LIMIT}."
        )

    interview = db.get(
        InterviewSession,
        interview_session_id
    )

    if interview is None:
        raise ValueError("Interview session not found.")

    query = (
        db.query(InterviewEvent)
        .filter(
            InterviewEvent.interview_session_id
            == interview_session_id,
            InterviewEvent.audience == audience,
            InterviewEvent.id > last_event_id,
        )
        .order_by(InterviewEvent.id.asc())
    )

    # Fetch one extra row to detect additional events.
    rows = query.limit(limit + 1).all()

    has_more = len(rows) > limit
    selected_events = rows[:limit]

    next_cursor = (
        selected_events[-1].id
        if selected_events
        else last_event_id
    )

    return {
        "interview_session_id": interview_session_id,
        "audience": audience,
        "events": [
            serialize_event(event)
            for event in selected_events
        ],
        "has_more": has_more,
        "next_cursor": next_cursor,
    }


# 7. GET LATEST EVENT ID

def get_latest_event_id(
    db: Session,
    interview_session_id: int,
    audience: str = "candidate",
):
    if audience not in ALLOWED_AUDIENCES:
        raise ValueError("Invalid event audience.")

    interview = db.get(
        InterviewSession,
        interview_session_id
    )

    if interview is None:
        raise ValueError("Interview session not found.")

    event = (
        db.query(InterviewEvent.id)
        .filter(
            InterviewEvent.interview_session_id
            == interview_session_id,
            InterviewEvent.audience == audience,
        )
        .order_by(
            InterviewEvent.id.desc()
        )
        .first()
    )

    return event[0] if event else 0


# 8. GET EVENT BY ID

def get_interview_event(
    db: Session,
    interview_session_id: int,
    event_id: int,
    audience: str = "candidate",
):
    if type(event_id) is not int or event_id <= 0:
        raise ValueError("Invalid event ID.")

    if audience not in ALLOWED_AUDIENCES:
        raise ValueError("Invalid event audience.")

    return (
        db.query(InterviewEvent)
        .filter(
            InterviewEvent.id == event_id,
            InterviewEvent.interview_session_id
            == interview_session_id,
            InterviewEvent.audience == audience,
        )
        .first()
    )