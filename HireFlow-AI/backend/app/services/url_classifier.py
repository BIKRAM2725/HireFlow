
import json

from openai import (
    OpenAI,
    RateLimitError,
    APIConnectionError,
    APIStatusError
)

from pydantic import BaseModel, Field

from app.config import GROQ_API_KEY, GROQ_MODEL


# 1. INITIALIZE GROQ CLIENT

client = OpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1"
)


# 2. URL CLASSIFICATION SCHEMA

class ClassifiedURL(BaseModel):

    url: str
    category: str
    confidence: float = Field(ge=0, le=1)
    evidence: str


class URLClassificationResult(BaseModel):

    github_profiles: list[ClassifiedURL] = Field(default_factory=list)
    github_repositories: list[ClassifiedURL] = Field(default_factory=list)
    linkedin_profiles: list[ClassifiedURL] = Field(default_factory=list)
    portfolio_urls: list[ClassifiedURL] = Field(default_factory=list)
    live_project_urls: list[ClassifiedURL] = Field(default_factory=list)
    other_professional_urls: list[ClassifiedURL] = Field(default_factory=list)
    unclassified_urls: list[ClassifiedURL] = Field(default_factory=list)


# 3. GROQ STRUCTURED OUTPUT SCHEMA

URL_SCHEMA = {
    "type": "object",
    "properties": {
        "url": {"type": "string"},
        "category": {"type": "string"},
        "confidence": {"type": "number"},
        "evidence": {"type": "string"}
    },
    "required": ["url", "category", "confidence", "evidence"],
    "additionalProperties": False
}

CLASSIFICATION_SCHEMA = {
    "type": "object",
    "properties": {
        category: {
            "type": "array",
            "items": URL_SCHEMA
        }
        for category in [
            "github_profiles",
            "github_repositories",
            "linkedin_profiles",
            "portfolio_urls",
            "live_project_urls",
            "other_professional_urls",
            "unclassified_urls"
        ]
    },
    "required": [
        "github_profiles",
        "github_repositories",
        "linkedin_profiles",
        "portfolio_urls",
        "live_project_urls",
        "other_professional_urls",
        "unclassified_urls"
    ],
    "additionalProperties": False
}


# 4. CLASSIFY RESUME URLS USING GROQ AI

def classify_urls_with_ai(
    resume_text: str,
    detected_urls: list[str]
) -> dict:

    if not detected_urls:
        return URLClassificationResult().model_dump()

    prompt = f"""
You are an expert resume analysis assistant.

Analyze the resume and classify every supplied URL.

Categories:

1. github_profiles
2. github_repositories
3. linkedin_profiles
4. portfolio_urls
5. live_project_urls
6. other_professional_urls
7. unclassified_urls

Rules:

- Use the resume context to understand each URL.
- Do not invent or modify URLs.
- Every supplied URL must appear exactly once.
- A GitHub repository is different from a GitHub profile.
- A personal portfolio is different from a deployed project.
- Do not classify every website as a portfolio.
- Use unclassified_urls when uncertain.
- Confidence must be between 0 and 1.
- Evidence must explain the classification.
- Return empty arrays when a category has no URLs.

Resume context:
{resume_text[:12000]}

Detected URLs:
{json.dumps(detected_urls)}
"""

    try:

        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "You classify professional URLs from resumes."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "resume_url_classification",
                    "strict": True,
                    "schema": CLASSIFICATION_SCHEMA
                }
            }
        )

        content = response.choices[0].message.content

        if not content:
            raise ValueError("Groq returned an empty response.")

        result = URLClassificationResult.model_validate(
            json.loads(content)
        )

        # Validate that every detected URL appears exactly once
        classified_urls = [
            item["url"]
            for category in result.model_dump().values()
            for item in category
        ]

        if sorted(classified_urls) != sorted(detected_urls):
            raise ValueError(
                "AI classification did not preserve all detected URLs."
            )

        return result.model_dump()

    except RateLimitError as error:
        raise RuntimeError(
            "Groq free-tier rate limit reached. Try again later."
        ) from error

    except APIConnectionError as error:
        raise RuntimeError(
            "Could not connect to Groq API."
        ) from error

    except APIStatusError as error:
        raise RuntimeError(
            f"Groq API returned status {error.status_code}."
        ) from error
