from pathlib import Path
from urllib.parse import urlparse
import hashlib
import subprocess
import re

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPOSITORIES_DIR = PROJECT_ROOT / "data" / "repositories"


def validate_github_url(url):

    parsed = urlparse(url.strip())

    if (
        parsed.scheme != "https"
        or parsed.netloc.lower() != "github.com"
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(
            "Enter a valid HTTPS GitHub repository URL."
        )

    path = parsed.path.strip("/")

    if path.endswith(".git"):
        path = path[:-4]

    parts = path.split("/")

    if len(parts) != 2:
        raise ValueError(
            "URL must contain owner and repository name."
        )

    owner, repo = parts

    if not all(
        re.fullmatch(r"[A-Za-z0-9_.-]+", part)
        and part not in {".", ".."}
        for part in parts
    ):
        raise ValueError("Invalid repository name.")

    return f"https://github.com/{owner}/{repo}.git"


def clone_repository(url):

    url = validate_github_url(url)

    repo_name = url.split("/")[-1].removesuffix(".git")

    repo_hash = hashlib.sha256(
        url.encode()
    ).hexdigest()[:12]

    repo_path = REPOSITORIES_DIR / f"{repo_name}_{repo_hash}"

    REPOSITORIES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if repo_path.exists():

        if not (repo_path / ".git").is_dir():
            raise RuntimeError("Invalid cached repository.")

        return repo_path

    subprocess.run(
        [
            "git",
            "-c",
            "core.hooksPath=/dev/null",
            "clone",
            "--depth",
            "1",
            "--",
            url,
            str(repo_path)
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=180
    )

    return repo_path


def get_repository_commit(repo_path):

    result = subprocess.run(
        ["git", "-C", str(repo_path), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True
    )

    return result.stdout.strip()


if __name__ == "__main__":

    url = "https://github.com/pallets/click"

    repo_path = clone_repository(url)

    print("Repository loaded successfully!")
    print("Repository path:", repo_path)
    print("Commit:", get_repository_commit(repo_path))
