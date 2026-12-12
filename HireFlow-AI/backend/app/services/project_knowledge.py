import hashlib
import json
import os
import random
import re
import shutil
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

from openai import (
    OpenAI,
    APIConnectionError,
    APITimeoutError,
    BadRequestError,
    InternalServerError,
    RateLimitError,
)

from app.config import GROQ_API_KEY, GROQ_MODEL


# 1. CONFIGURATION

client = OpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1",
    timeout=90.0,
    max_retries=0,
)

MAX_CHUNK_CHARS = 4000
MAX_OUTPUT_TOKENS = 2200
MAX_SYNTHESIS_TOKENS = 3000
MAX_TOKEN_RECOVERY_TOKENS = 4000

MAX_API_ATTEMPTS = 3
MAX_TOKEN_RECOVERY_ATTEMPTS = 1
BASE_RETRY_DELAY = 10
MAX_RETRY_DELAY = 180

SYNTHESIS_BATCH_SIZE = 8

CHECKPOINT_DIR = (
    Path(__file__).resolve().parents[2]
    / ".hireflow_checkpoints"
)


# 2. STRICT JSON SCHEMAS

EVIDENCE_SCHEMA = {
    "type": "object",
    "properties": {
        "file": {"type": "string"},
        "claim": {"type": "string"},
        "quote": {"type": "string"},
    },
    "required": ["file", "claim", "quote"],
    "additionalProperties": False,
}

CHUNK_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "components": {"type": "array", "items": {"type": "string"}},
        "technologies": {"type": "array", "items": {"type": "string"}},
        "algorithms": {"type": "array", "items": {"type": "string"}},
        "api_endpoints": {"type": "array", "items": {"type": "string"}},
        "data_flows": {"type": "array", "items": {"type": "string"}},
        "limitations": {"type": "array", "items": {"type": "string"}},
        "evidence": {"type": "array", "items": EVIDENCE_SCHEMA},
    },
    "required": [
        "summary",
        "components",
        "technologies",
        "algorithms",
        "api_endpoints",
        "data_flows",
        "limitations",
        "evidence",
    ],
    "additionalProperties": False,
}

PROJECT_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "project_overview": {"type": "string"},
        "architecture": {"type": "array", "items": {"type": "string"}},
        "technologies": {"type": "array", "items": {"type": "string"}},
        "components": {"type": "array", "items": {"type": "string"}},
        "algorithms": {"type": "array", "items": {"type": "string"}},
        "api_endpoints": {"type": "array", "items": {"type": "string"}},
        "data_flows": {"type": "array", "items": {"type": "string"}},
        "limitations": {"type": "array", "items": {"type": "string"}},
        "evidence": {"type": "array", "items": EVIDENCE_SCHEMA},
        "unknowns": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "project_overview",
        "architecture",
        "technologies",
        "components",
        "algorithms",
        "api_endpoints",
        "data_flows",
        "limitations",
        "evidence",
        "unknowns",
    ],
    "additionalProperties": False,
}


# 3. REPOSITORY NORMALIZATION

def normalize_repository_url(repository):
    if isinstance(repository, str):
        value = repository.strip()
        if value:
            return value.rstrip("/")

    if isinstance(repository, dict):
        for key in ("html_url", "repository_url", "repo_url"):
            value = repository.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip().rstrip("/")

        full_name = repository.get("full_name")
        if isinstance(full_name, str) and full_name.strip():
            return f"https://github.com/{full_name.strip().strip('/')}"

        owner = repository.get("owner")
        name = repository.get("name")

        if isinstance(owner, dict):
            owner = owner.get("login")

        if isinstance(owner, str) and isinstance(name, str):
            if owner.strip() and name.strip():
                return f"https://github.com/{owner.strip()}/{name.strip()}"

        nested = repository.get("repository")
        if isinstance(nested, dict):
            return normalize_repository_url(nested)

        value = repository.get("url")
        if isinstance(value, str) and value.strip():
            return value.strip().rstrip("/")

    raise ValueError(
        "Unable to identify the GitHub repository URL from project data."
    )


# 4. CHUNK IDENTIFICATION

def get_chunk_id(index, chunk):
    value = f"{index}:{chunk}"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def get_content_id(chunk):
    return hashlib.sha256(chunk.encode("utf-8")).hexdigest()


def get_checkpoint_path(repository_url, analysis_id):
    repository_url = normalize_repository_url(repository_url)
    repository_name = re.sub(
        r"[^a-zA-Z0-9_-]",
        "_",
        repository_url.rstrip("/").split("/")[-1],
    )
    return CHECKPOINT_DIR / f"{repository_name}_{analysis_id[:16]}.json"


# 5. CHECKPOINT STORAGE

def save_checkpoint(checkpoint_path, data):
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = checkpoint_path.with_suffix(".tmp")
    backup_path = checkpoint_path.with_suffix(".bak")

    # Preserve the previous readable checkpoint before replacing it.
    if checkpoint_path.exists():
        try:
            with open(checkpoint_path, "r", encoding="utf-8") as file:
                previous = json.load(file)

            if isinstance(previous, dict):
                shutil.copy2(checkpoint_path, backup_path)

        except (json.JSONDecodeError, OSError):
            pass

    # Write atomically so an interrupted write does not replace the old file.
    with open(temporary_path, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.flush()
        os.fsync(file.fileno())

    os.replace(temporary_path, checkpoint_path)


def load_checkpoint(checkpoint_path):
    backup_path = checkpoint_path.with_suffix(".bak")

    for path in (checkpoint_path, backup_path):
        if not path.exists():
            continue

        try:
            with open(path, "r", encoding="utf-8") as file:
                data = json.load(file)

            if isinstance(data, dict):
                if path == backup_path:
                    print("Recovered checkpoint from backup file.")
                return data

        except (json.JSONDecodeError, OSError):
            continue

    if checkpoint_path.exists() or backup_path.exists():
        raise RuntimeError(
            "Primary and backup checkpoints are unreadable. "
            "Manual recovery is required."
        )

    return None


# 6. SOURCE CHUNK PREPARATION

def prepare_source_chunks(files):
    """Split source files into deterministic, size-limited chunks."""
    chunks = []

    for source_file in files:
        file_path = source_file.get("path", "unknown")
        content = source_file.get("content", "")

        if not content:
            continue

        current_chunk = ""
        current_header = f"FILE: {file_path}\n"
        max_content_size = MAX_CHUNK_CHARS - len(current_header)

        if max_content_size <= 100:
            raise ValueError(f"Source file path is too long: {file_path}")

        for line_number, line in enumerate(content.splitlines(), start=1):
            line_text = f"{line_number}: {line}\n"

            # Split unusually long lines while retaining the source file path.
            if len(line_text) > max_content_size:
                if current_chunk:
                    chunks.append(current_header + current_chunk)
                    current_chunk = ""

                fragment_size = max(1, max_content_size - 100)
                for start in range(0, len(line_text), fragment_size):
                    fragment = line_text[start:start + fragment_size]
                    chunks.append(current_header + fragment)
                continue

            if (
                len(current_header)
                + len(current_chunk)
                + len(line_text)
                > MAX_CHUNK_CHARS
            ):
                chunks.append(current_header + current_chunk)
                current_chunk = ""

            current_chunk += line_text

        if current_chunk:
            chunks.append(current_header + current_chunk)

    return chunks


# 7. NORMALIZE AND VALIDATE SAVED CHUNK RESULTS

def normalize_chunk_result(result):
    if not isinstance(result, dict):
        raise ValueError("Invalid saved chunk result.")

    normalized = {
        "summary": str(result.get("summary", ""))[:400]
    }

    list_fields = (
        "components",
        "technologies",
        "algorithms",
        "api_endpoints",
        "data_flows",
        "limitations",
    )

    for field in list_fields:
        value = result.get(field, [])
        if not isinstance(value, list):
            value = []

        normalized[field] = [
            str(item)
            for item in value
            if isinstance(item, (str, int, float))
        ]

    evidence = result.get("evidence", [])
    if not isinstance(evidence, list):
        evidence = []

    normalized["evidence"] = []
    for item in evidence:
        if isinstance(item, dict):
            normalized["evidence"].append({
                "file": str(item.get("file", "")),
                "claim": str(item.get("claim", "")),
                "quote": str(item.get("quote", "")),
            })

    return normalized


def validate_schema_data(data, schema, path="$" ):
    expected_type = schema.get("type")

    if expected_type == "object":
        if not isinstance(data, dict):
            raise ValueError(f"{path} must be an object.")

        properties = schema.get("properties", {})
        required = schema.get("required", [])

        missing = [key for key in required if key not in data]
        if missing:
            raise ValueError(f"{path} is missing required keys: {missing}")

        extra = [key for key in data if key not in properties]
        if extra:
            raise ValueError(f"{path} contains unexpected keys: {extra}")

        for key, child_schema in properties.items():
            if key in data:
                validate_schema_data(data[key], child_schema, f"{path}.{key}")

    elif expected_type == "array":
        if not isinstance(data, list):
            raise ValueError(f"{path} must be an array.")

        item_schema = schema.get("items")
        if item_schema:
            for index, item in enumerate(data):
                validate_schema_data(item, item_schema, f"{path}[{index}]")

    elif expected_type == "string":
        if not isinstance(data, str):
            raise ValueError(f"{path} must be a string.")


# 8. API ERROR CLASSIFICATION AND DIAGNOSTICS

def get_error_details(error):
    details = {
        "type": type(error).__name__,
        "message": str(error)[:2000],
    }

    response = getattr(error, "response", None)
    if response is not None:
        details["status_code"] = getattr(response, "status_code", None)

    body = getattr(error, "body", None)
    if body is not None:
        try:
            details["response_body"] = json.dumps(
                body,
                ensure_ascii=False,
                default=str,
            )[:3000]
        except (TypeError, ValueError):
            details["response_body"] = str(body)[:3000]

    return details


def is_daily_quota_error(error):
    """Daily token quota errors must not be retried."""
    text = json.dumps(
        get_error_details(error),
        ensure_ascii=False,
    ).lower()

    markers = (
        "tokens per day",
        "token per day",
        "daily token limit",
        "tokens_per_day",
        "tpd",
    )
    return any(marker in text for marker in markers)


def is_completion_budget_error(error):
    text = json.dumps(
        get_error_details(error),
        ensure_ascii=False,
    ).lower()

    markers = (
        "max completion tokens",
        "max_completion_tokens",
        "max_tokens reached",
        "completion tokens reached",
        "output was truncated",
        "missing required content",
    )
    return any(marker in text for marker in markers)


def _parse_duration_seconds(value):
    """Parse values such as '45s', '2m', or '3m31.68s'."""
    if not value:
        return None

    value = str(value).strip().lower()

    try:
        return float(value)
    except ValueError:
        pass

    matches = re.findall(r"([\d.]+)\s*(ms|s|m|h)", value)
    if not matches:
        return None

    total = 0.0
    for number, unit in matches:
        amount = float(number)
        if unit == "ms":
            total += amount / 1000
        elif unit == "s":
            total += amount
        elif unit == "m":
            total += amount * 60
        elif unit == "h":
            total += amount * 3600

    return total if total > 0 else None


def get_retry_delay(error, attempt):
    delay = min(
        BASE_RETRY_DELAY * (2 ** attempt),
        MAX_RETRY_DELAY,
    )

    response = getattr(error, "response", None)
    if response is not None:
        headers = response.headers

        retry_after = headers.get("retry-after")
        parsed_retry_after = _parse_duration_seconds(retry_after)

        if parsed_retry_after is None and retry_after:
            try:
                retry_date = parsedate_to_datetime(retry_after)
                parsed_retry_after = max(
                    0.0,
                    (retry_date - datetime.now(retry_date.tzinfo)).total_seconds(),
                )
            except (TypeError, ValueError, OverflowError):
                parsed_retry_after = None

        if parsed_retry_after is not None:
            delay = max(delay, parsed_retry_after)

        reset_tokens = headers.get("x-ratelimit-reset-tokens")
        parsed_reset = _parse_duration_seconds(reset_tokens)
        if parsed_reset is not None:
            delay = max(delay, parsed_reset)

    return delay + random.uniform(0, 1.5)


def record_failure(checkpoint_path, checkpoint, error, stage, chunk_number=None):
    failure_time = datetime.now(timezone.utc).isoformat()

    failure = {
        "stage": stage,
        "chunk_number": chunk_number,
        "error": get_error_details(error),
        "failed_at": failure_time,
    }

    checkpoint.setdefault("failures", []).append(failure)
    checkpoint["failure"] = failure
    checkpoint["status"] = "paused"
    checkpoint["resume_approved"] = False
    checkpoint["notification"] = {
        "event": "project_analysis_failed",
        "status": "pending",
        "created_at": failure_time,
        "attempts": 0,
    }

    save_checkpoint(checkpoint_path, checkpoint)


# 9. GROQ API WITH BOUNDED RETRIES AND TOKEN RECOVERY

def ask_groq(
    prompt,
    response_schema,
    schema_name,
    max_tokens=MAX_OUTPUT_TOKENS,
):
    transient_attempts = 0
    token_recovery_attempts = 0
    token_budget = max_tokens

    while transient_attempts < MAX_API_ATTEMPTS:
        try:
            response = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a senior software architect. "
                            "Analyze source code carefully. Never invent facts. "
                            "Return only JSON matching the supplied schema."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_completion_tokens=token_budget,
                reasoning_effort="low",
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema_name,
                        "strict": True,
                        "schema": response_schema,
                    },
                },
            )

        except BadRequestError as error:
            if (
                is_completion_budget_error(error)
                and token_recovery_attempts < MAX_TOKEN_RECOVERY_ATTEMPTS
                and token_budget < MAX_TOKEN_RECOVERY_TOKENS
            ):
                token_recovery_attempts += 1
                token_budget = min(
                    max(token_budget + 800, int(token_budget * 1.5)),
                    MAX_TOKEN_RECOVERY_TOKENS,
                )
                print(
                    "Completion budget reached. Retrying once with "
                    f"{token_budget} completion tokens."
                )
                continue

            # Schema/configuration errors are not automatically retried.
            raise

        except RateLimitError as error:
            # TPD cannot be fixed by a short retry. Pause and await quota reset.
            if is_daily_quota_error(error):
                print("Daily token quota reached. Stopping without retry.")
                raise

            transient_attempts += 1
            if transient_attempts >= MAX_API_ATTEMPTS:
                raise

            delay = get_retry_delay(error, transient_attempts - 1)
            if delay > MAX_RETRY_DELAY:
                print(
                    f"Server retry window is {delay:.0f}s, above the configured "
                    f"{MAX_RETRY_DELAY}s limit. Pausing instead of retrying early."
                )
                raise

            print(
                f"Temporary rate limit. Attempt "
                f"{transient_attempts}/{MAX_API_ATTEMPTS - 1}; "
                f"retrying in {delay:.0f}s."
            )
            time.sleep(delay)
            continue

        except (APIConnectionError, APITimeoutError, InternalServerError) as error:
            transient_attempts += 1
            if transient_attempts >= MAX_API_ATTEMPTS:
                raise

            delay = get_retry_delay(error, transient_attempts - 1)
            if delay > MAX_RETRY_DELAY:
                raise

            print(
                f"Temporary API error: {type(error).__name__}. "
                f"Attempt {transient_attempts}/{MAX_API_ATTEMPTS - 1}; "
                f"retrying in {delay:.0f}s."
            )
            time.sleep(delay)
            continue

        if not response.choices:
            raise ValueError("Groq returned no response choices.")

        choice = response.choices[0]
        message = choice.message

        if getattr(message, "refusal", None):
            raise RuntimeError(f"Groq refused the request: {message.refusal}")

        if choice.finish_reason == "length":
            if (
                token_recovery_attempts < MAX_TOKEN_RECOVERY_ATTEMPTS
                and token_budget < MAX_TOKEN_RECOVERY_TOKENS
            ):
                token_recovery_attempts += 1
                token_budget = min(
                    max(token_budget + 800, int(token_budget * 1.5)),
                    MAX_TOKEN_RECOVERY_TOKENS,
                )
                print(
                    "Response truncated. Retrying once with "
                    f"{token_budget} completion tokens."
                )
                continue

            raise ValueError(
                "Groq response was truncated after token recovery."
            )

        content = message.content
        if not content:
            raise ValueError("Groq returned an empty response.")

        result = json.loads(content)
        validate_schema_data(result, response_schema)
        return result

    raise RuntimeError("Groq API attempts exhausted.")


# 10. ANALYZE ONE SOURCE CHUNK

def analyze_source_chunk(chunk, chunk_number, total_chunks):
    prompt = f"""
Analyze this source code chunk from a software project.

Chunk: {chunk_number} of {total_chunks}

Return these fields:
summary, components, technologies, algorithms,
api_endpoints, data_flows, limitations, evidence.

Evidence fields: file, claim, quote.

Rules:
- Only report facts supported by this chunk.
- Do not assume the candidate wrote this code.
- Do not invent missing features.
- Return at most 2 items per list.
- Return at most 1 evidence item.
- Keep summary under 250 characters.
- Focus on implementation details and avoid repetition.
- Copy evidence quotes exactly from the source.
- Use empty arrays when information is unavailable.
- Return valid JSON matching the required schema.

SOURCE CODE:

{chunk}
"""

    return ask_groq(
        prompt,
        CHUNK_RESPONSE_SCHEMA,
        "chunk_analysis",
        max_tokens=MAX_OUTPUT_TOKENS,
    )


# 11. COMPACT SYNTHESIS INPUTS

def compact_chunk_result(result):
    result = normalize_chunk_result(result)

    return {
        "summary": result["summary"][:300],
        "components": result["components"][:2],
        "technologies": result["technologies"][:2],
        "algorithms": result["algorithms"][:2],
        "api_endpoints": result["api_endpoints"][:2],
        "data_flows": result["data_flows"][:2],
        "limitations": result["limitations"][:2],
        "evidence": result["evidence"][:1],
    }


def compact_project_result(result):
    return {
        "project_overview": str(result.get("project_overview", ""))[:400],
        "architecture": result.get("architecture", [])[:4],
        "technologies": result.get("technologies", [])[:6],
        "components": result.get("components", [])[:6],
        "algorithms": result.get("algorithms", [])[:4],
        "api_endpoints": result.get("api_endpoints", [])[:5],
        "data_flows": result.get("data_flows", [])[:4],
        "limitations": result.get("limitations", [])[:4],
        "evidence": result.get("evidence", [])[:2],
        "unknowns": result.get("unknowns", [])[:4],
    }


# 12. SYNTHESIZE ONE BATCH

def synthesize_project_knowledge(
    results,
    repository_url,
    batch_number,
    total_batches,
):
    compact_results = [
        compact_chunk_result(item)
        for item in results
    ]

    prompt = f"""
You are a senior software architect.

Repository: {repository_url}

Task: Analyze synthesis batch {batch_number} of {total_batches}.

Analysis data:
{json.dumps(compact_results, ensure_ascii=False)}

Return these fields:
project_overview, architecture, technologies, components,
algorithms, api_endpoints, data_flows, limitations,
evidence, unknowns.

Rules:
- Report only findings supported by the supplied analysis.
- Consolidate duplicates within this batch.
- Do not invent features or architecture.
- Do not assume candidate ownership.
- Preserve exact file paths and evidence quotes.
- Use empty arrays when information is unavailable.
- Keep the overview concise.
- Return valid JSON matching the required schema.
"""

    return ask_groq(
        prompt,
        PROJECT_RESPONSE_SCHEMA,
        "project_batch",
        max_tokens=MAX_SYNTHESIS_TOKENS,
    )


# 13. FINAL LOCAL CONSOLIDATION

def merge_synthesis_batches(batch_results):
    """Deterministically combine saved batches without another LLM call."""
    if not batch_results:
        raise ValueError("No synthesis batches available.")

    merged = {
        "project_overview": "",
        "architecture": [],
        "technologies": [],
        "components": [],
        "algorithms": [],
        "api_endpoints": [],
        "data_flows": [],
        "limitations": [],
        "evidence": [],
        "unknowns": [],
    }

    list_fields = (
        "architecture",
        "technologies",
        "components",
        "algorithms",
        "api_endpoints",
        "data_flows",
        "limitations",
        "unknowns",
    )

    seen_values = {field: set() for field in list_fields}
    seen_evidence = set()
    overview_parts = []

    for batch_number, result in enumerate(batch_results, start=1):
        validate_schema_data(result, PROJECT_RESPONSE_SCHEMA)

        overview = result.get("project_overview", "")
        if isinstance(overview, str) and overview.strip():
            normalized_overview = overview.strip()
            if normalized_overview.casefold() not in {
                item.casefold() for item in overview_parts
            }:
                overview_parts.append(normalized_overview)

        for field in list_fields:
            values = result.get(field, [])
            for value in values:
                if not isinstance(value, str):
                    continue

                value = value.strip()
                if not value:
                    continue

                normalized = value.casefold()
                if normalized not in seen_values[field]:
                    seen_values[field].add(normalized)
                    merged[field].append(value)

        for item in result.get("evidence", []):
            if not isinstance(item, dict):
                continue

            evidence = {
                "file": str(item.get("file", "")),
                "claim": str(item.get("claim", "")),
                "quote": str(item.get("quote", "")),
            }

            key = (
                evidence["file"],
                evidence["claim"],
                evidence["quote"],
            )

            if key not in seen_evidence:
                seen_evidence.add(key)
                merged["evidence"].append(evidence)

    merged["project_overview"] = (
        "Project overview compiled from saved synthesis batches:\n"
        + "\n".join(f"- {item}" for item in overview_parts)
    )

    merged["consolidation_method"] = "local_batch_merge"
    merged["synthesis_batch_count"] = len(batch_results)

    return merged


# 14. VERIFY SOURCE EVIDENCE

def verify_evidence(knowledge, files):
    source_map = {
        item.get("path"): item.get("content", "")
        for item in files
    }

    verified = []
    unverified = []

    for item in knowledge.get("evidence", []):
        file_path = item.get("file", "")
        quote = item.get("quote", "")
        source_content = source_map.get(file_path, "")

        if isinstance(quote, str) and quote and quote in source_content:
            verified.append(item)
        else:
            unverified.append(item)

    knowledge["verified_evidence"] = verified
    knowledge["unverified_evidence"] = unverified
    return knowledge


# 15. CHECKPOINT MIGRATION AND EXACT CHUNK REUSE

def collect_reusable_chunks(repository_url, chunks, current_path):
    reusable = {}
    source_paths = []
    paused_sources = []

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    records = []

    current_data = load_checkpoint(current_path)
    if current_data:
        records.append((current_path, current_data))

    safe_name = re.sub(
        r"[^a-zA-Z0-9_-]",
        "_",
        repository_url.rstrip("/").split("/")[-1],
    )

    old_paths = sorted(
        CHECKPOINT_DIR.glob(f"{safe_name}_*.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )

    for path in old_paths:
        if path.resolve() == current_path.resolve():
            continue

        old_data = load_checkpoint(path)
        if old_data:
            records.append((path, old_data))

    for path, data in records:
        try:
            old_repository = normalize_repository_url(
                data.get("repository")
            )
        except ValueError:
            continue

        if old_repository != repository_url:
            continue

        old_results = data.get("completed_chunks", {})
        if not isinstance(old_results, dict):
            continue

        try:
            old_total = int(data.get("total_chunks", 0))
        except (ValueError, TypeError):
            old_total = 0

        matched_from_file = 0

        for current_index, chunk in enumerate(chunks):
            current_id = get_chunk_id(current_index, chunk)
            if current_id in reusable:
                continue

            candidate_result = old_results.get(current_id)

            if candidate_result is None:
                for old_index in range(old_total):
                    old_id = get_chunk_id(old_index, chunk)
                    if old_id in old_results:
                        candidate_result = old_results[old_id]
                        break

            if candidate_result is None:
                candidate_result = old_results.get(get_content_id(chunk))

            if candidate_result is None:
                continue

            try:
                normalized = normalize_chunk_result(candidate_result)
                validate_schema_data(normalized, CHUNK_RESPONSE_SCHEMA)
            except (ValueError, TypeError):
                continue

            reusable[current_id] = normalized
            matched_from_file += 1

        if matched_from_file:
            source_paths.append({
                "file": path.name,
                "reused_chunks": matched_from_file,
            })

            if data.get("status") == "paused":
                paused_sources.append(path.name)

    return {
        "completed_chunks": reusable,
        "source_paths": source_paths,
        "paused_sources": paused_sources,
    }


def inspect_checkpoint_reuse(project_data):
    files = project_data.get("files", [])
    repository_url = normalize_repository_url(
        project_data.get("repository")
    )
    chunks = prepare_source_chunks(files)

    analysis_hash = hashlib.sha256(
        json.dumps(
            {"repository": repository_url, "chunks": chunks},
            ensure_ascii=False,
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    checkpoint_path = get_checkpoint_path(
        repository_url,
        analysis_hash,
    )

    reusable = collect_reusable_chunks(
        repository_url,
        chunks,
        checkpoint_path,
    )

    return {
        "repository": repository_url,
        "total_chunks": len(chunks),
        "reusable_chunks": len(reusable["completed_chunks"]),
        "remaining_chunks": len(chunks) - len(reusable["completed_chunks"]),
        "checkpoint_path": str(checkpoint_path),
        "source_checkpoints": reusable["source_paths"],
        "paused_sources": reusable["paused_sources"],
    }


# 16. MAIN PROJECT ANALYSIS WITH RESUME

def analyze_project_knowledge(project_data, resume_approved=False):
    files = project_data.get("files", [])
    if not isinstance(files, list) or not files:
        raise ValueError("No source files available for project analysis.")

    repository_url = normalize_repository_url(
        project_data.get("repository")
    )
    chunks = prepare_source_chunks(files)

    if not chunks:
        raise ValueError("No source chunks could be prepared.")

    # Keep the fingerprint format stable to preserve existing checkpoints.
    analysis_hash = hashlib.sha256(
        json.dumps(
            {"repository": repository_url, "chunks": chunks},
            ensure_ascii=False,
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    checkpoint_path = get_checkpoint_path(
        repository_url,
        analysis_hash,
    )
    checkpoint = load_checkpoint(checkpoint_path)
    is_new_checkpoint = checkpoint is None

    if checkpoint is not None:
        if checkpoint.get("analysis_hash") != analysis_hash:
            raise RuntimeError("Checkpoint fingerprint mismatch.")

    if checkpoint is None:
        checkpoint = {
            "analysis_hash": analysis_hash,
            "repository": repository_url,
            "total_chunks": len(chunks),
            "completed_chunks": {},
            "synthesis_batches": {},
            "final_knowledge": None,
            "status": "in_progress",
            "resume_approved": False,
            "failures": [],
            "migration": {},
        }

    # Recover only exact source-chunk matches from older runs.
    reusable = collect_reusable_chunks(
        repository_url,
        chunks,
        checkpoint_path,
    )
    completed_chunks = checkpoint.setdefault("completed_chunks", {})
    newly_reused = 0

    for chunk_id, result in reusable["completed_chunks"].items():
        if chunk_id not in completed_chunks:
            completed_chunks[chunk_id] = result
            newly_reused += 1

    checkpoint["total_chunks"] = len(chunks)
    checkpoint["migration"] = {
        "reused_this_run": newly_reused,
        "source_checkpoints": reusable["source_paths"],
    }

    # A new run that imports results from a paused run requires approval.
    if (
        is_new_checkpoint
        and reusable["paused_sources"]
        and newly_reused > 0
    ):
        checkpoint["status"] = "paused"
        checkpoint["failure"] = {
            "stage": "previous_analysis",
            "error_type": "PreviousCheckpointPaused",
            "error_message": (
                "Reusable results came from a paused analysis. "
                "Human approval is required before continuation."
            ),
            "source_checkpoints": reusable["paused_sources"],
        }
        checkpoint["notification"] = {
            "event": "project_analysis_failed",
            "status": "pending",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "attempts": 0,
        }

    checkpoint["completed_chunks"] = completed_chunks
    checkpoint.setdefault("synthesis_batches", {})
    checkpoint.setdefault("failures", [])

    save_checkpoint(checkpoint_path, checkpoint)

    # Require human approval after an explicit failure.
    if checkpoint.get("status") == "paused":
        if not resume_approved:
            raise PermissionError(
                "Analysis is paused. Human approval is required before resuming."
            )

        checkpoint["status"] = "in_progress"
        checkpoint["resume_approved"] = True
        checkpoint.pop("failure", None)

        notification = checkpoint.get("notification")
        if isinstance(notification, dict):
            notification["status"] = "acknowledged"
            notification["acknowledged_at"] = datetime.now(
                timezone.utc
            ).isoformat()

        save_checkpoint(checkpoint_path, checkpoint)

    print(f"Repository: {repository_url}")
    print(f"Total source chunks: {len(chunks)}")
    print(f"Already completed: {len(completed_chunks)}")
    print(f"Newly recovered chunks: {newly_reused}")

    # Analyze only unfinished chunks.
    for index, chunk in enumerate(chunks):
        chunk_id = get_chunk_id(index, chunk)
        if chunk_id in completed_chunks:
            print(f"Skipping completed chunk {index + 1}/{len(chunks)}")
            continue

        print(f"Analyzing chunk {index + 1}/{len(chunks)}")

        try:
            result = analyze_source_chunk(
                chunk,
                index + 1,
                len(chunks),
            )
            completed_chunks[chunk_id] = normalize_chunk_result(result)
            checkpoint["completed_chunks"] = completed_chunks
            save_checkpoint(checkpoint_path, checkpoint)

            print(
                f"Checkpoint saved: "
                f"{len(completed_chunks)}/{len(chunks)}"
            )

        except Exception as error:
            record_failure(
                checkpoint_path,
                checkpoint,
                error,
                stage="chunk_analysis",
                chunk_number=index + 1,
            )
            print("Analysis paused. Completed chunks are preserved.")
            raise RuntimeError(
                f"Analysis stopped at chunk {index + 1}."
            ) from error

    # Restore all chunk results in source order.
    ordered_results = []
    for index, chunk in enumerate(chunks):
        chunk_id = get_chunk_id(index, chunk)
        if chunk_id not in completed_chunks:
            raise RuntimeError(
                f"Missing checkpoint result for chunk {index + 1}."
            )
        ordered_results.append(completed_chunks[chunk_id])

    # Synthesize in small batches and save every completed batch.
    total_batches = (
        len(ordered_results) + SYNTHESIS_BATCH_SIZE - 1
    ) // SYNTHESIS_BATCH_SIZE
    synthesis_batches = checkpoint["synthesis_batches"]

    for batch_index in range(total_batches):
        batch_key = f"batch_{batch_index + 1}"
        if batch_key in synthesis_batches:
            print(
                f"Skipping completed synthesis batch "
                f"{batch_index + 1}/{total_batches}"
            )
            continue

        start = batch_index * SYNTHESIS_BATCH_SIZE
        batch_results = ordered_results[
            start:start + SYNTHESIS_BATCH_SIZE
        ]

        print(
            f"Synthesizing batch "
            f"{batch_index + 1}/{total_batches}"
        )

        try:
            batch_knowledge = synthesize_project_knowledge(
                batch_results,
                repository_url=repository_url,
                batch_number=batch_index + 1,
                total_batches=total_batches,
            )
            validate_schema_data(
                batch_knowledge,
                PROJECT_RESPONSE_SCHEMA,
            )
            synthesis_batches[batch_key] = batch_knowledge
            checkpoint["synthesis_batches"] = synthesis_batches
            save_checkpoint(checkpoint_path, checkpoint)

            print(
                f"Synthesis checkpoint saved: "
                f"{len(synthesis_batches)}/{total_batches}"
            )

        except Exception as error:
            record_failure(
                checkpoint_path,
                checkpoint,
                error,
                stage="synthesis_batch",
                chunk_number=batch_index + 1,
            )
            raise RuntimeError(
                f"Synthesis paused at batch {batch_index + 1}."
            ) from error

    # Final consolidation is local: no extra Groq request or token usage.
    if checkpoint.get("final_knowledge"):
        print("Using saved final project knowledge.")
        knowledge = checkpoint["final_knowledge"]

    else:
        print("Consolidating saved synthesis batches locally.")

        ordered_batches = []
        for index in range(total_batches):
            batch_key = f"batch_{index + 1}"
            if batch_key not in synthesis_batches:
                raise RuntimeError(
                    f"Missing synthesis checkpoint: {batch_key}"
                )
            ordered_batches.append(synthesis_batches[batch_key])

        try:
            knowledge = merge_synthesis_batches(ordered_batches)
            knowledge = verify_evidence(knowledge, files)

            checkpoint["final_knowledge"] = knowledge
            checkpoint["status"] = "completed"
            checkpoint["final_consolidation_method"] = "local_batch_merge"
            checkpoint.pop("failure", None)

            save_checkpoint(checkpoint_path, checkpoint)
            print("Final project knowledge saved successfully.")

        except Exception as error:
            record_failure(
                checkpoint_path,
                checkpoint,
                error,
                stage="final_consolidation",
            )
            raise RuntimeError(
                "Final consolidation failed. "
                "Saved analysis and synthesis batches are preserved."
            ) from error

    return {
        "repository": repository_url,
        "total_chunks": len(chunks),
        "completed_chunks": len(completed_chunks),
        "total_synthesis_batches": total_batches,
        "completed_synthesis_batches": len(synthesis_batches),
        "analysis_complete": (
            len(completed_chunks) == len(chunks)
            and len(synthesis_batches) == total_batches
            and checkpoint.get("status") == "completed"
        ),
        "checkpoint_path": str(checkpoint_path),
        "status": checkpoint["status"],
        "knowledge": knowledge,
    }
