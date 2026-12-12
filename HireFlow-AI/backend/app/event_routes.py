import asyncio
import json
import re
import time

from fastapi import (
    APIRouter,
    HTTPException,
    Header,
    Query,
    Request,
)

from fastapi.responses import StreamingResponse

from app.database import SessionLocal
from app.models import InterviewSession

from app.services.interview_event_service import (
    get_interview_events_after,
    get_latest_event_id,
)


# 1. CONFIGURATION

POLL_INTERVAL_SECONDS = 0.75
HEARTBEAT_INTERVAL_SECONDS = 15
EVENT_BATCH_SIZE = 50
RECONNECT_DELAY_MS = 3000


# 2. ROUTER

router = APIRouter(
    tags=["Interview Event Stream"]
)


# 3. READ EVENTS USING A SEPARATE DATABASE SESSION

def read_candidate_events(
    interview_session_id: int,
    last_event_id: int,
):
    db = SessionLocal()

    try:
        return get_interview_events_after(
            db=db,
            interview_session_id=interview_session_id,
            last_event_id=last_event_id,
            audience="candidate",
            limit=EVENT_BATCH_SIZE,
        )

    finally:
        db.close()


# 4. FORMAT SERVER-SENT EVENT

def format_sse_event(event: dict) -> str:

    event_id = event["id"]

    event_name = re.sub(
        r"[^a-zA-Z0-9_.-]",
        "_",
        event["event_type"]
    )

    data = json.dumps(
        event["payload"],
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )

    return (
        f"id: {event_id}\n"
        f"event: {event_name}\n"
        f"data: {data}\n\n"
    )


# 5. SSE EVENT STREAM

async def interview_event_stream(
    request: Request,
    interview_session_id: int,
    initial_cursor: int,
):
    cursor = initial_cursor
    last_heartbeat = time.monotonic()

    # Tell the browser how soon to reconnect.
    yield f"retry: {RECONNECT_DELAY_MS}\n\n"

    # Initial connection event.
    yield ": connected\n\n"

    while True:

        # Stop streaming when browser disconnects.
        if await request.is_disconnected():
            break

        try:
            batch = await asyncio.to_thread(
                read_candidate_events,
                interview_session_id,
                cursor,
            )

        except Exception:
            # Do not expose internal database diagnostics.
            yield (
                "event: stream_error\n"
                'data: {"message":"Event stream interrupted. Reconnect to resume."}\n\n'
            )
            break

        events = batch["events"]

        if events:

            for event in events:

                cursor = event["id"]

                yield format_sse_event(event)

                last_heartbeat = time.monotonic()

            # Immediately fetch another batch if necessary.
            if batch["has_more"]:
                continue

        else:

            current_time = time.monotonic()

            # Send a heartbeat to keep the connection alive.
            if (
                current_time - last_heartbeat
                >= HEARTBEAT_INTERVAL_SECONDS
            ):
                yield ": keep-alive\n\n"
                last_heartbeat = current_time

        await asyncio.sleep(
            POLL_INTERVAL_SECONDS
        )


# 6. VALIDATE INITIAL EVENT CURSOR

def resolve_event_cursor(
    last_event_id: str | None,
    query_cursor: int | None,
):

    if last_event_id is not None:

        try:
            cursor = int(last_event_id.strip())

        except (ValueError, TypeError):
            raise HTTPException(
                status_code=400,
                detail="Invalid Last-Event-ID header."
            )

    elif query_cursor is not None:
        cursor = query_cursor

    else:
        cursor = 0

    if cursor < 0:
        raise HTTPException(
            status_code=400,
            detail="Event cursor cannot be negative."
        )

    return cursor


# 7. INTERVIEW SSE ENDPOINT

@router.get(
    "/api/v1/interviews/{interview_session_id}/events",
    response_class=StreamingResponse,
)
async def stream_interview_events(
    request: Request,
    interview_session_id: int,
    last_event_id: str | None = Header(
        default=None,
        alias="Last-Event-ID",
    ),
    cursor: int | None = Query(
        default=None,
        ge=0,
    ),
):

    # 1. Resolve reconnect cursor.
    initial_cursor = resolve_event_cursor(
        last_event_id,
        cursor,
    )

    # 2. Validate interview and cursor before streaming.
    db = SessionLocal()

    try:
        interview = db.get(
            InterviewSession,
            interview_session_id
        )

        if interview is None:
            raise HTTPException(
                status_code=404,
                detail="Interview session not found."
            )

        latest_cursor = get_latest_event_id(
            db=db,
            interview_session_id=interview_session_id,
            audience="candidate",
        )

        if initial_cursor > latest_cursor:
            raise HTTPException(
                status_code=400,
                detail="Event cursor is ahead of the latest available event."
            )

    finally:
        db.close()

    # 3. Start streaming after database session is closed.
    return StreamingResponse(
        interview_event_stream(
            request=request,
            interview_session_id=interview_session_id,
            initial_cursor=initial_cursor,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )