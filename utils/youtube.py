"""
YouTube Transcript Fetcher
Extracts the full text transcript from a YouTube video URL.

Uses youtube-transcript-api as primary method, with yt-dlp as fallback
for videos where auto-generated captions are the only option.
"""

import logging
import re
from typing import Optional

logger = logging.getLogger(__name__)

# Regex to extract YouTube video ID from various URL formats
_YT_ID_PATTERN = re.compile(
    r"(?:youtube\.com/watch\?v=|youtu\.be/|youtube\.com/embed/)([A-Za-z0-9_-]{11})"
)


class YouTubeTranscriptFetcher:
    """
    Fetches and concatenates the transcript of a YouTube video.

    Usage:
        fetcher = YouTubeTranscriptFetcher()
        text = fetcher.fetch("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
    """

    def fetch(self, url: str, language: str = "en") -> str:
        """
        Fetch transcript text for the given YouTube URL.

        Args:
            url:      Full YouTube video URL.
            language: Preferred transcript language code (default: 'en').

        Returns:
            Full transcript as a single string.

        Raises:
            ValueError: If video ID cannot be parsed from URL.
            RuntimeError: If transcript cannot be retrieved by any method.
        """
        video_id = self._extract_video_id(url)
        if not video_id:
            raise ValueError(f"Could not extract video ID from URL: {url}")

        logger.info(f"Fetching transcript for video ID: {video_id}")

        # Method 1: youtube-transcript-api (preferred — returns structured captions)
        transcript = self._fetch_via_transcript_api(video_id, language)
        if transcript:
            logger.info(f"Transcript fetched via youtube-transcript-api ({len(transcript)} chars).")
            return transcript

        # Method 2: yt-dlp (fallback — downloads subtitle file and parses it)
        transcript = self._fetch_via_ytdlp(url)
        if transcript:
            logger.info(f"Transcript fetched via yt-dlp ({len(transcript)} chars).")
            return transcript

        raise RuntimeError(
            f"Could not retrieve transcript for {url}. "
            "The video may have disabled captions or is age-restricted."
        )

    # ------------------------------------------------------------------ #
    # Private helpers                                                       #
    # ------------------------------------------------------------------ #

    def _extract_video_id(self, url: str) -> Optional[str]:
        match = _YT_ID_PATTERN.search(url)
        return match.group(1) if match else None

    def _fetch_via_transcript_api(self, video_id: str, language: str) -> Optional[str]:
        try:
            from youtube_transcript_api import YouTubeTranscriptApi, NoTranscriptFound

            # Try requested language first, then fall back to any available
            try:
                transcript_list = YouTubeTranscriptApi.get_transcript(
                    video_id, languages=[language]
                )
            except NoTranscriptFound:
                logger.warning(
                    f"No '{language}' transcript found. Trying auto-generated captions."
                )
                transcript_list = YouTubeTranscriptApi.get_transcript(video_id)

            return self._join_transcript_segments(transcript_list)

        except ImportError:
            logger.warning("youtube-transcript-api not installed. Trying fallback.")
            return None
        except Exception as exc:
            logger.warning(f"youtube-transcript-api failed: {exc}")
            return None

    def _fetch_via_ytdlp(self, url: str) -> Optional[str]:
        try:
            import yt_dlp
            import tempfile
            import os
            import json

            with tempfile.TemporaryDirectory() as tmpdir:
                opts = {
                    "skip_download": True,
                    "writeautomaticsub": True,
                    "writesubtitles": True,
                    "subtitlesformat": "json3",
                    "outtmpl": os.path.join(tmpdir, "%(id)s.%(ext)s"),
                    "quiet": True,
                }
                with yt_dlp.YoutubeDL(opts) as ydl:
                    ydl.download([url])

                for fname in os.listdir(tmpdir):
                    if fname.endswith(".json3"):
                        fpath = os.path.join(tmpdir, fname)
                        with open(fpath) as f:
                            data = json.load(f)
                        return self._parse_json3_subtitles(data)

            return None

        except ImportError:
            logger.warning("yt-dlp not installed. Cannot fetch transcript.")
            return None
        except Exception as exc:
            logger.warning(f"yt-dlp fallback failed: {exc}")
            return None

    def _join_transcript_segments(self, segments: list) -> str:
        """Concatenate transcript segment dicts into a single text string."""
        texts = [seg.get("text", "").strip() for seg in segments]
        return " ".join(t for t in texts if t)

    def _parse_json3_subtitles(self, data: dict) -> Optional[str]:
        """Parse yt-dlp json3 subtitle format into plain text."""
        try:
            parts = []
            for event in data.get("events", []):
                for seg in event.get("segs", []):
                    text = seg.get("utf8", "").strip()
                    if text and text != "\n":
                        parts.append(text)
            return " ".join(parts) if parts else None
        except Exception:
            return None
