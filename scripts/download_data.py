"""Download competition files with a Kaggle access token."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

import requests


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--competition",
        default="lmsys-chatbot-arena",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/raw"),
    )
    parser.add_argument(
        "--token-file",
        type=Path,
        default=Path.home() / ".kaggle" / "access_token",
    )
    return parser.parse_args()


def load_token(path: Path) -> str:
    token = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    if not token and path.exists():
        token = path.read_text(encoding="utf-8").strip()
    if not token:
        raise RuntimeError(
            "Set KAGGLE_API_TOKEN or place an access token at "
            f"{path}"
        )
    return token


def main() -> None:
    args = parse_args()
    token = load_token(args.token_file)
    session = requests.Session()
    session.headers.update(
        {
            "Authorization": f"Bearer {token}",
            "User-Agent": "FITE3010-Arena/0.1",
        }
    )
    api_root = f"https://www.kaggle.com/api/v1/competitions/data"

    files: list[str] = []
    page_token = ""
    while True:
        params = {"pageSize": 200}
        if page_token:
            params["pageToken"] = page_token
        response = session.get(
            f"{api_root}/list/{args.competition}",
            params=params,
            timeout=60,
        )
        if response.status_code == 403:
            raise RuntimeError(
                "Kaggle rules must be accepted before download: "
                f"https://www.kaggle.com/competitions/{args.competition}/rules"
            )
        response.raise_for_status()
        payload = response.json()
        page_files = [item["name"] for item in payload.get("files", [])]
        files.extend(page_files)
        page_token = payload.get("nextPageToken", "")
        if not page_token or not page_files:
            break

    if not files:
        raise RuntimeError("Kaggle returned no competition files")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_lines: list[str] = []
    for name in files:
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe competition file name: {name!r}")
        target = args.output_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)

        print(f"Downloading {name} -> {target}")
        with session.get(
            f"{api_root}/download/{args.competition}/{name}",
            stream=True,
            timeout=300,
            allow_redirects=True,
        ) as response:
            if response.status_code == 403:
                raise RuntimeError(
                    "Kaggle rules must be accepted before download: "
                    f"https://www.kaggle.com/competitions/{args.competition}/rules"
                )
            response.raise_for_status()
            with target.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=8 * 1024 * 1024):
                    if chunk:
                        handle.write(chunk)

        digest = hashlib.sha256()
        with target.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        manifest_lines.append(f"{digest.hexdigest()}  {relative.as_posix()}")
        print(f"  {target.stat().st_size:,} bytes")

    manifest_path = args.output_dir.parent / "manifest.sha256"
    manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
