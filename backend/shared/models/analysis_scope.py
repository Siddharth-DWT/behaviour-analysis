"""
Which channels of a recording get analysed — one definition for the upload
routes, the pipeline and the /v1 API.

Every session is transcribed; the two switches decide what is analysed on top:

  run_audio  run_video   result
  ---------  ---------   ------------------------------------------------------
  true       true        voice + language + conversation + video + fusion (default)
  true       false       voice + language + conversation, even for a video file
  false      true        face, body and gaze; the transcript is still produced
                         because the video rules need to know who is speaking
  false      false       transcript only

run_behavioural=false is the older master switch and still means transcript only.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


def _enabled(config: dict, key: str) -> bool:
    """A missing or null switch is on (the default for every caller so far)."""
    value = config.get(key)
    return True if value is None else bool(value)


@dataclass(frozen=True)
class AnalysisScope:
    audio: bool
    video: bool

    @classmethod
    def from_config(cls, analysis_config: Optional[dict], *, has_video: bool) -> "AnalysisScope":
        config = analysis_config or {}
        behavioural = _enabled(config, "run_behavioural")
        return cls(
            audio=behavioural and _enabled(config, "run_audio"),
            video=behavioural and has_video and _enabled(config, "run_video"),
        )

    @property
    def transcript_only(self) -> bool:
        return not (self.audio or self.video)

    @staticmethod
    def wants_only_video(analysis_config: Optional[dict]) -> bool:
        """True for an explicit video-only request — impossible on an audio file."""
        config = analysis_config or {}
        return (
            _enabled(config, "run_behavioural")
            and not _enabled(config, "run_audio")
            and _enabled(config, "run_video")
        )

    def to_dict(self) -> dict[str, bool]:
        return {"transcript": True, "audio_analysis": self.audio, "video_analysis": self.video}
