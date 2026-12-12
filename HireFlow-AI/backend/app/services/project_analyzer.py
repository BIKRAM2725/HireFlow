
import os
import requests

from urllib.parse import urlparse, quote


# 1. GITHUB CONFIGURATION

GITHUB_API = "https://api.github.com"

MAX_FILE_SIZE = 100_000
MAX_TOTAL_BYTES = 5_000_000
REQUEST_TIMEOUT = 20


# 2. EXCLUDED DIRECTORIES

EXCLUDED_DIRS = {
    "node_modules",
    "dist",
    "build",
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".next",
    ".expo",
    ".vercel",
    "coverage",
    "vendor",
    "target",
    "out",
    "temp",
    "cache",
}


# 3. EXCLUDED FILES

EXCLUDED_FILES = {
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
}

EXCLUDED_EXTENSIONS = {
    ".pyc", ".pyo", ".jpg", ".jpeg", ".png",
    ".gif", ".webp", ".mp4", ".mov", ".avi",
    ".pdf", ".zip", ".exe", ".dll", ".so",
    ".pem", ".key", ".p12", ".pfx",
}


# 4. ALLOWED PROJECT FILES

ALLOWED_EXTENSIONS = {
    ".py", ".js", ".jsx", ".ts", ".tsx",
    ".java", ".cpp", ".c", ".h", ".cs",
    ".go", ".rs", ".php", ".html", ".css",
    ".json", ".yaml", ".yml", ".toml",
    ".md", ".txt", ".sql", ".sh",
}


IMPORTANT_FILES = {
    "readme.md",
    "package.json",
    "requirements.txt",
    "pyproject.toml",
    "dockerfile",
    "docker-compose.yml",
    "makefile",
}


# 5. VALIDATE GITHUB REPOSITORY URL

def parse_github_url(repo_url):

    parsed = urlparse(repo_url)

    if parsed.netloc.lower() not in {
        "github.com",
        "www.github.com",
    }:
        raise ValueError("Only GitHub repository URLs are supported.")

    parts = [
        part for part in parsed.path.strip("/").split("/")
        if part
    ]

    if len(parts) != 2:
        raise ValueError("Provide an exact GitHub repository URL.")

    owner, repo = parts

    if repo.endswith(".git"):
        repo = repo[:-4]

    if not owner or not repo:
        raise ValueError("Invalid GitHub repository URL.")

    return owner, repo


# 6. FETCH REPOSITORY INFORMATION

def get_repository_info(owner, repo):

    url = f"{GITHUB_API}/repos/{owner}/{repo}"

    response = requests.get(
        url,
        timeout=REQUEST_TIMEOUT
    )

    if response.status_code == 404:
        raise ValueError("Repository not found or not publicly accessible.")

    response.raise_for_status()

    data = response.json()

    if data.get("private"):
        raise ValueError("Private repositories are not supported.")

    return {
        "name": data.get("full_name"),
        "description": data.get("description"),
        "language": data.get("language"),
        "default_branch": data.get("default_branch"),
        "stars": data.get("stargazers_count"),
        "url": data.get("html_url"),
    }


# 7. CHECK WHETHER A FILE IS SAFE

def is_analyzable_file(path, size):

    parts = path.lower().split("/")
    filename = parts[-1]

    if size is None or size > MAX_FILE_SIZE:
        return False

    if any(part in EXCLUDED_DIRS for part in parts[:-1]):
        return False

    if filename.startswith(".env"):
        return False

    if filename in EXCLUDED_FILES:
        return False

    extension = os.path.splitext(filename)[1]

    if extension in EXCLUDED_EXTENSIONS:
        return False

    if filename in IMPORTANT_FILES:
        return True

    return extension in ALLOWED_EXTENSIONS


# 8. PRIORITIZE PROJECT FILES

def get_file_priority(path):

    normalized = path.lower()
    filename = normalized.split("/")[-1]
    parts = normalized.split("/")

    if filename == "readme.md":
        return 1

    if filename in IMPORTANT_FILES:
        return 2

    if any(part in {"core", "services", "models"} for part in parts):
        return 3

    if any(part in {"routers", "routes", "controllers"} for part in parts):
        return 4

    if "src" in parts:
        return 5

    if any(part in {"backend", "frontend", "app"} for part in parts):
        return 6

    return 7


# 9. FETCH COMPLETE REPOSITORY FILE TREE

def get_repository_files(owner, repo, branch):

    encoded_branch = quote(branch, safe="")

    url = (
        f"{GITHUB_API}/repos/{owner}/{repo}"
        f"/git/trees/{encoded_branch}?recursive=1"
    )

    response = requests.get(
        url,
        timeout=REQUEST_TIMEOUT
    )

    response.raise_for_status()

    data = response.json()

    if data.get("truncated"):
        raise ValueError(
            "GitHub returned a truncated repository tree. "
            "Complete discovery requires paginated tree traversal."
        )

    files = []

    for item in data.get("tree", []):

        if item.get("type") != "blob":
            continue

        path = item.get("path", "")
        size = item.get("size")

        if is_analyzable_file(path, size):

            files.append({
                "path": path,
                "size": size,
                "priority": get_file_priority(path),
            })

    files.sort(
        key=lambda file: (
            file["priority"],
            file["path"].lower()
        )
    )

    return files


# 10. FETCH SOURCE CODE CONTENT

def get_file_content(owner, repo, branch, file_path):

    encoded_branch = quote(branch, safe="")

    encoded_path = "/".join(
        quote(part, safe="")
        for part in file_path.split("/")
    )

    url = (
        f"https://raw.githubusercontent.com/"
        f"{owner}/{repo}/{encoded_branch}/{encoded_path}"
    )

    response = requests.get(
        url,
        timeout=REQUEST_TIMEOUT
    )

    response.raise_for_status()

    return response.content


# 11. ANALYZE COMPLETE ELIGIBLE REPOSITORY

def analyze_github_project(repo_url):

    owner, repo = parse_github_url(repo_url)

    repository = get_repository_info(owner, repo)

    branch = repository["default_branch"]

    file_list = get_repository_files(
        owner,
        repo,
        branch
    )

    analyzed_files = []
    skipped_files = []

    total_bytes = 0

    for file in file_list:

        path = file["path"]

        if total_bytes + file["size"] > MAX_TOTAL_BYTES:

            skipped_files.append({
                "path": path,
                "reason": "Total content budget reached",
            })

            continue

        try:

            content_bytes = get_file_content(
                owner,
                repo,
                branch,
                path
            )

            if len(content_bytes) > MAX_FILE_SIZE:

                skipped_files.append({
                    "path": path,
                    "reason": "File exceeds size limit",
                })

                continue

            content = content_bytes.decode("utf-8")

            analyzed_files.append({
                "path": path,
                "size": len(content_bytes),
                "priority": file["priority"],
                "content": content,
            })

            total_bytes += len(content_bytes)

        except (requests.RequestException, UnicodeDecodeError) as error:

            skipped_files.append({
                "path": path,
                "reason": str(error),
            })

    return {
        "repository": repository,
        "total_eligible_files": len(file_list),
        "total_files_analyzed": len(analyzed_files),
        "total_files_skipped": len(skipped_files),
        "total_content_bytes": total_bytes,
        "analysis_complete": len(skipped_files) == 0,
        "files": analyzed_files,
        "skipped_files": skipped_files,
    }
