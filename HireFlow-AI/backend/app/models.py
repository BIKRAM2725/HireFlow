from datetime import datetime, timezone

from sqlalchemy import (
    Column,
    Integer,
    String,
    Text,
    DateTime,
    ForeignKey,
    JSON,
    UniqueConstraint
)

from sqlalchemy.orm import relationship

from app.database import Base


def get_current_time():
    return datetime.now(timezone.utc)


# 1. JOB POSITION MODEL

class JobPosition(Base):

    __tablename__ = "job_positions"

    id = Column(Integer, primary_key=True, index=True)

    title = Column(String(200), nullable=False)

    company_name = Column(String(200), nullable=True)

    description = Column(Text, nullable=False)

    required_skills = Column(Text, nullable=True)

    required_experience_years = Column(Integer, default=0)

    location = Column(String(200), nullable=True)

    employment_type = Column(String(100), nullable=True)

    created_at = Column(
        DateTime(timezone=True),
        default=get_current_time
    )

    interviews = relationship(
        "InterviewSession",
        back_populates="job",
        cascade="all, delete-orphan"
    )


# 2. CANDIDATE MODEL

class Candidate(Base):

    __tablename__ = "candidates"

    id = Column(Integer, primary_key=True, index=True)

    full_name = Column(String(200), nullable=False)

    email = Column(String(200), nullable=False, index=True)

    phone = Column(String(30), nullable=True)

    # Resume information
    resume_url = Column(String(1000), nullable=True)

    resume_file_path = Column(String(1000), nullable=True)

    # Project information
    github_url = Column(String(1000), nullable=True)

    live_project_url = Column(String(1000), nullable=True)

    created_at = Column(
        DateTime(timezone=True),
        default=get_current_time
    )

    interviews = relationship(
        "InterviewSession",
        back_populates="candidate",
        cascade="all, delete-orphan"
    )


# 3. INTERVIEW SESSION MODEL

class InterviewSession(Base):

    __tablename__ = "interview_sessions"

    id = Column(Integer, primary_key=True, index=True)

    candidate_id = Column(
        Integer,
        ForeignKey("candidates.id"),
        nullable=False
    )

    job_position_id = Column(
        Integer,
        ForeignKey("job_positions.id"),
        nullable=False
    )

    # Interview schedule
    scheduled_at = Column(
        DateTime(timezone=True),
        nullable=True,
        index=True
    )

    timezone = Column(
        String(100),
        default="Asia/Kolkata"
    )

    duration_minutes = Column(Integer, default=45)

    status = Column(
        String(50),
        default="draft"
    )

    # Customizable automation timings
    preparation_before_minutes = Column(
        Integer,
        default=1440
    )

    invitation_before_minutes = Column(
        Integer,
        default=30
    )

    room_open_before_minutes = Column(
        Integer,
        default=15
    )

    joining_grace_minutes = Column(
        Integer,
        default=10
    )

    # Interview configuration
    interview_sections = Column(
        JSON,
        nullable=True,
        default=list
    )

    evaluation_criteria = Column(
        JSON,
        nullable=True,
        default=dict
    )

    created_at = Column(
        DateTime(timezone=True),
        default=get_current_time
    )

    # Relationships
    candidate = relationship(
        "Candidate",
        back_populates="interviews"
    )

    job = relationship(
        "JobPosition",
        back_populates="interviews"
    )

    question_banks = relationship(
        "InterviewQuestionBank",
        back_populates="interview",
        cascade="all, delete-orphan",
        order_by="InterviewQuestionBank.created_at"
    )

    turns = relationship(
        "InterviewTurn",
        back_populates="interview",
        cascade="all, delete-orphan",
        order_by="InterviewTurn.turn_number"
    )

    events = relationship(
        "InterviewEvent",
        back_populates="interview",
        cascade="all, delete-orphan",
        order_by="InterviewEvent.id"
    )


# 4. INTERVIEW QUESTION BANK MODEL

class InterviewQuestionBank(Base):

    __tablename__ = "interview_question_banks"

    id = Column(Integer, primary_key=True, index=True)

    interview_session_id = Column(
        Integer,
        ForeignKey("interview_sessions.id"),
        nullable=False,
        index=True
    )

    # Question bank information
    job_title = Column(
        String(200),
        nullable=False
    )

    job_description_snapshot = Column(
        Text,
        nullable=False
    )

    required_skills = Column(
        JSON,
        nullable=False,
        default=list
    )

    project_repository = Column(
        String(1000),
        nullable=True
    )

    # Complete generated question bank JSON
    question_bank = Column(
        JSON,
        nullable=False,
        default=dict
    )

    # pending, completed, failed
    generation_status = Column(
        String(30),
        nullable=False,
        default="pending",
        index=True
    )

    generation_error = Column(
        Text,
        nullable=True
    )

    # Timestamps
    created_at = Column(
        DateTime(timezone=True),
        default=get_current_time
    )

    updated_at = Column(
        DateTime(timezone=True),
        default=get_current_time,
        onupdate=get_current_time
    )

    completed_at = Column(
        DateTime(timezone=True),
        nullable=True
    )

    # Relationships
    interview = relationship(
        "InterviewSession",
        back_populates="question_banks"
    )

    turns = relationship(
        "InterviewTurn",
        back_populates="question_bank"
    )


# 5. INTERVIEW TURN MODEL

class InterviewTurn(Base):

    __tablename__ = "interview_turns"

    __table_args__ = (
        UniqueConstraint(
            "interview_session_id",
            "turn_number",
            name="uq_interview_turn_session_number"
        ),
    )

    id = Column(Integer, primary_key=True, index=True)

    interview_session_id = Column(
        Integer,
        ForeignKey("interview_sessions.id"),
        nullable=False,
        index=True
    )

    question_bank_id = Column(
        Integer,
        ForeignKey("interview_question_banks.id"),
        nullable=False
    )

    # Question sequence
    turn_number = Column(
        Integer,
        nullable=False
    )

    # fixed or dynamic
    question_type = Column(
        String(20),
        nullable=False
    )

    # Links a dynamic question to its parent question
    parent_turn_id = Column(
        Integer,
        ForeignKey("interview_turns.id"),
        nullable=True
    )

    source_question_id = Column(
        String(50),
        nullable=True
    )

    # Question information
    category = Column(
        String(100),
        nullable=True
    )

    difficulty = Column(
        String(50),
        nullable=True
    )

    question_text = Column(
        Text,
        nullable=False
    )

    expected_answer = Column(
        Text,
        nullable=True
    )

    evaluation_rubric = Column(
        JSON,
        nullable=True,
        default=list
    )

    source_evidence = Column(
        JSON,
        nullable=True,
        default=list
    )

    dynamic_reason = Column(
        Text,
        nullable=True
    )

    # Candidate response
    candidate_answer = Column(
        Text,
        nullable=True
    )

    answer_source = Column(
        String(30),
        nullable=True
    )

    evaluation = Column(
        JSON,
        nullable=True,
        default=dict
    )

    # pending, asked, answered, skipped
    status = Column(
        String(30),
        nullable=False,
        default="pending",
        index=True
    )

    # Question and answer timestamps
    asked_at = Column(
        DateTime(timezone=True),
        nullable=True
    )

    answered_at = Column(
        DateTime(timezone=True),
        nullable=True
    )

    created_at = Column(
        DateTime(timezone=True),
        default=get_current_time
    )

    # Relationships
    interview = relationship(
        "InterviewSession",
        back_populates="turns"
    )

    question_bank = relationship(
        "InterviewQuestionBank",
        back_populates="turns"
    )

    # Parent-child relationship for dynamic questions
    parent_turn = relationship(
        "InterviewTurn",
        remote_side=[id],
        back_populates="follow_up_turns"
    )

    follow_up_turns = relationship(
        "InterviewTurn",
        back_populates="parent_turn"
    )


# 6. INTERVIEW EVENT MODEL

class InterviewEvent(Base):

    __tablename__ = "interview_events"

    id = Column(
        Integer,
        primary_key=True,
        index=True
    )

    interview_session_id = Column(
        Integer,
        ForeignKey("interview_sessions.id"),
        nullable=False,
        index=True
    )

    # Example: question_ready, evaluation_completed
    event_type = Column(
        String(100),
        nullable=False,
        index=True
    )

    # candidate, interviewer, system
    audience = Column(
        String(30),
        nullable=False,
        default="candidate",
        index=True
    )

    # Event-specific data
    payload = Column(
        JSON,
        nullable=False,
        default=dict
    )

    created_at = Column(
        DateTime(timezone=True),
        default=get_current_time,
        nullable=False
    )

    # Relationship
    interview = relationship(
        "InterviewSession",
        back_populates="events"
    )