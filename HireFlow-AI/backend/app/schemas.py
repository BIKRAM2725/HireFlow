
from pydantic import BaseModel, EmailStr, ConfigDict
from typing import Optional
from datetime import datetime

# 1. CANDIDATE CREATE SCHEMA

class CandidateCreate(BaseModel):

    full_name: str

    email: EmailStr

    phone: Optional[str] = None

    resume_url: Optional[str] = None

    github_url: Optional[str] = None

    live_project_url: Optional[str] = None


# 2. CANDIDATE RESPONSE SCHEMA

class CandidateResponse(CandidateCreate):

    id: int

    model_config = ConfigDict(from_attributes=True)


# 3. JOB POSITION CREATE SCHEMA

class JobPositionCreate(BaseModel):

    title: str

    company_name: Optional[str] = None

    description: str

    required_skills: Optional[str] = None

    required_experience_years: int = 0

    location: Optional[str] = None

    employment_type: Optional[str] = None


# 4. JOB POSITION RESPONSE SCHEMA

class JobPositionResponse(JobPositionCreate):

    id: int

    model_config = ConfigDict(from_attributes=True)

# 5. INTERVIEW SESSION CREATE SCHEMA

class InterviewSessionCreate(BaseModel):

    candidate_id: int

    job_position_id: int

    scheduled_at: Optional[datetime] = None

    timezone: str = "Asia/Kolkata"

    duration_minutes: int = 45

    preparation_before_minutes: int = 1440

    invitation_before_minutes: int = 30

    room_open_before_minutes: int = 15

    joining_grace_minutes: int = 10

    interview_sections: Optional[list] = None

    evaluation_criteria: Optional[dict] = None



# 6. INTERVIEW SESSION RESPONSE SCHEMA

class InterviewSessionResponse(InterviewSessionCreate):

    id: int

    created_at: datetime

    model_config = ConfigDict(from_attributes=True)
