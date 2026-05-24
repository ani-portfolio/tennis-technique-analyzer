"""Download a single YouTube clip to a target path using yt-dlp."""

import argparse
import subprocess
import sys
from pathlib import Path


def download(url: str, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "yt-dlp",
        # Video-only: no ffmpeg merge needed, and audio is unused in this project.
        # Prefers highest-quality mp4 stream up to 1080p.
        "--format", "bestvideo[ext=mp4][height<=1080]/bestvideo[ext=mp4]",
        "--output", str(out),
        "--no-playlist",
        url,
    ]
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        print(f"yt-dlp exited with code {result.returncode}", file=sys.stderr)
        sys.exit(result.returncode)
    print(f"Saved: {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download a YouTube clip.")
    parser.add_argument("url", help="YouTube URL")
    parser.add_argument("--out", required=True, type=Path, help="Output path, e.g. data/pro/federer_fh_01.mp4")
    args = parser.parse_args()
    download(args.url, args.out)


if __name__ == "__main__":
    main()
