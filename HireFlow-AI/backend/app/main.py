from fastapi import FastAPI, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import engine, Base, get_db
from app import models
from app.schemas import (
    CandidateCreate,
    CandidateResponse,
    JobPositionCreate,
    JobPositionResponse,
    InterviewSessionCreate,
    InterviewSessionResponse
)

from app.question_bank_routes import router as question_bank_router
from app.event_routes import router as event_router
from app.interview_delivery_routes import router as interview_delivery_router

app = FastAPI(
    title="HireFlow AI",
    description="Autonomous AI Interview Engine",
    version="1.0.0"
)

# 1. REGISTER ROUTERS

app.include_router(question_bank_router)
app.include_router(event_router)
app.include_router(interview_delivery_router)

# 2. CREATE DATABASE TABLES

Base.metadata.create_all(bind=engine)


# 3. HOME API

@app.get("/")
async def home():
    return {
        "project": "HireFlow AI",
        "message": "Welcome to HireFlow AI",
        "status": "running"
    }


# 4. HEALTH CHECK API

@app.get("/api/v1/health")
async def health_check():
    return {
        "status": "healthy",
        "service": "AI Interview Engine",
        "database": "connected"
    }


# 5. CREATE CANDIDATE API

@app.post(
    "/api/v1/candidates",
    response_model=CandidateResponse,
    status_code=201
)
def create_candidate(
    candidate: CandidateCreate,
    db: Session = Depends(get_db)
):

    existing_candidate = db.query(models.Candidate).filter(
        models.Candidate.email == candidate.email
    ).first()

    if existing_candidate:
        raise HTTPException(
            status_code=409,
            detail="Candidate with this email already exists"
        )

    new_candidate = models.Candidate(
        **candidate.model_dump()
    )

    db.add(new_candidate)
    db.commit()
    db.refresh(new_candidate)

    return new_candidate


# 6. GET ALL CANDIDATES API

@app.get(
    "/api/v1/candidates",
    response_model=list[CandidateResponse]
)
def get_candidates(db: Session = Depends(get_db)):

    candidates = db.query(models.Candidate).all()

    return candidates


# 7. CREATE JOB POSITION API

@app.post(
    "/api/v1/jobs",
    response_model=JobPositionResponse,
    status_code=201
)
def create_job(
    job: JobPositionCreate,
    db: Session = Depends(get_db)
):

    new_job = models.JobPosition(
        **job.model_dump()
    )

    db.add(new_job)
    db.commit()
    db.refresh(new_job)

    return new_job


# 8. GET ALL JOB POSITIONS API

@app.get(
    "/api/v1/jobs",
    response_model=list[JobPositionResponse]
)
def get_jobs(db: Session = Depends(get_db)):

    jobs = db.query(models.JobPosition).all()

    return jobs


# 9. CREATE INTERVIEW SESSION API

@app.post(
    "/api/v1/interviews",
    response_model=InterviewSessionResponse,
    status_code=201
)
def create_interview(
    interview: InterviewSessionCreate,
    db: Session = Depends(get_db)
):

    candidate = db.query(models.Candidate).filter(
        models.Candidate.id == interview.candidate_id
    ).first()

    if not candidate:
        raise HTTPException(
            status_code=404,
            detail="Candidate not found"
        )

    job = db.query(models.JobPosition).filter(
        models.JobPosition.id == interview.job_position_id
    ).first()

    if not job:
        raise HTTPException(
            status_code=404,
            detail="Job position not found"
        )

    new_interview = models.InterviewSession(
        **interview.model_dump()
    )

    db.add(new_interview)
    db.commit()
    db.refresh(new_interview)

    return new_interview


# 10. GET ALL INTERVIEWS API

@app.get(
    "/api/v1/interviews",
    response_model=list[InterviewSessionResponse]
)
def get_interviews(db: Session = Depends(get_db)):

    interviews = db.query(
        models.InterviewSession
    ).all()

    return interviews


# 11. GET INTERVIEW BY ID API

@app.get(
    "/api/v1/interviews/{interview_id}",
    response_model=InterviewSessionResponse
)
def get_interview(
    interview_id: int,
    db: Session = Depends(get_db)
):

    interview = db.query(
        models.InterviewSession
    ).filter(
        models.InterviewSession.id == interview_id
    ).first()

    if not interview:
        raise HTTPException(
            status_code=404,
            detail="Interview session not found"
        )

    return interview


# 12. UPDATE INTERVIEW STATUS API

@app.patch("/api/v1/interviews/{interview_id}/status")
def update_interview_status(
    interview_id: int,
    status: str,
    db: Session = Depends(get_db)
):

    allowed_statuses = [
        "draft",
        "scheduled",
        "preparing",
        "ready",
        "in_progress",
        "completed",
        "cancelled"
    ]

    if status not in allowed_statuses:
        raise HTTPException(
            status_code=400,
            detail="Invalid interview status"
        )

    interview = db.query(
        models.InterviewSession
    ).filter(
        models.InterviewSession.id == interview_id
    ).first()

    if not interview:
        raise HTTPException(
            status_code=404,
            detail="Interview session not found"
        )

    interview.status = status

    db.commit()
    db.refresh(interview)

    return {
        "message": "Interview status updated successfully",
        "interview_id": interview.id,
        "status": interview.status
    }