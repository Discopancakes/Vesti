"""Speech in and out, locally.

* **Transcription** uses faster-whisper (CTranslate2), which runs Whisper on
  CPU at usable speed and never uploads audio.
* **Speech** uses Piper, a small neural TTS that sounds decent and starts fast.

Both are optional: if the package or model is missing, the relevant half is
reported unavailable and the rest of Vesti carries on. Nothing here imports its
dependency at module import time, so a machine without them still starts.
"""

from __future__ import annotations

import asyncio
import logging
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger("vesti.voice")


@dataclass
class Transcript:
    text: str
    language: str = ""
    duration: float = 0.0


class VoiceUnavailable(RuntimeError):
    """Raised when a speech backend is not installed or not configured."""


class SpeechToText:
    """Whisper transcription via faster-whisper.

    The model is loaded once, lazily, on first use -- loading takes seconds and
    most sessions never speak.
    """

    def __init__(self, settings: Any):
        self.settings = settings
        self._model = None
        self._load_failed = ""

    @property
    def available(self) -> bool:
        try:
            import faster_whisper  # noqa: F401
        except ImportError:
            return False
        return True

    def _load(self):
        if self._model is not None:
            return self._model
        if self._load_failed:
            raise VoiceUnavailable(self._load_failed)
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            self._load_failed = (
                "faster-whisper is not installed. Install it with: "
                'pip install "vesti[voice]"'
            )
            raise VoiceUnavailable(self._load_failed) from exc
        try:
            # int8 on CPU is the sane default for a home machine.
            self._model = WhisperModel(
                self.settings.voice.whisper_model, device="auto", compute_type="int8"
            )
        except Exception as exc:
            self._load_failed = f"could not load whisper model: {exc}"
            raise VoiceUnavailable(self._load_failed) from exc
        return self._model

    async def transcribe(self, audio: bytes, *, suffix: str = ".ogg") -> Transcript:
        """Transcribe an audio clip. Runs off the event loop."""
        return await asyncio.to_thread(self._transcribe_sync, audio, suffix)

    def _transcribe_sync(self, audio: bytes, suffix: str) -> Transcript:
        model = self._load()
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
            handle.write(audio)
            path = Path(handle.name)
        try:
            segments, info = model.transcribe(str(path), beam_size=5, vad_filter=True)
            text = " ".join(segment.text.strip() for segment in segments).strip()
        finally:
            path.unlink(missing_ok=True)
        return Transcript(
            text=text,
            language=getattr(info, "language", "") or "",
            duration=float(getattr(info, "duration", 0.0) or 0.0),
        )


class TextToSpeech:
    """Piper speech synthesis.

    Prefers the `piper` binary if it is on PATH (fastest to set up), and falls
    back to the Python package.
    """

    def __init__(self, settings: Any):
        self.settings = settings
        self._voice = None
        self._load_failed = ""

    @property
    def binary(self) -> str | None:
        return shutil.which("piper")

    @property
    def available(self) -> bool:
        if self.binary:
            return True
        try:
            import piper  # noqa: F401
        except ImportError:
            return False
        return True

    async def speak(self, text: str) -> bytes:
        """Synthesize speech and return WAV bytes."""
        text = text.strip()
        if not text:
            return b""
        if self.binary:
            return await self._speak_binary(text)
        return await asyncio.to_thread(self._speak_python, text)

    async def _speak_binary(self, text: str) -> bytes:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
            output = Path(handle.name)
        try:
            process = await asyncio.create_subprocess_exec(
                self.binary,
                "--model", self.settings.voice.piper_voice,
                "--output_file", str(output),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
            )
            _, stderr = await process.communicate(text.encode())
            if process.returncode != 0:
                raise VoiceUnavailable(
                    f"piper failed: {stderr.decode('utf-8', 'replace')[:300]}"
                )
            return output.read_bytes()
        finally:
            output.unlink(missing_ok=True)

    def _speak_python(self, text: str) -> bytes:
        import io
        import wave

        if self._load_failed:
            raise VoiceUnavailable(self._load_failed)
        if self._voice is None:
            try:
                from piper import PiperVoice
            except ImportError as exc:
                self._load_failed = (
                    "piper is not installed and no `piper` binary is on PATH. "
                    'Install it with: pip install "vesti[voice]"'
                )
                raise VoiceUnavailable(self._load_failed) from exc
            try:
                self._voice = PiperVoice.load(self.settings.voice.piper_voice)
            except Exception as exc:
                self._load_failed = f"could not load piper voice: {exc}"
                raise VoiceUnavailable(self._load_failed) from exc

        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as handle:
            self._voice.synthesize(text, handle)
        return buffer.getvalue()


class Voice:
    """Both directions, with a single availability report for `vesti doctor`."""

    def __init__(self, settings: Any):
        self.settings = settings
        self.stt = SpeechToText(settings)
        self.tts = TextToSpeech(settings)

    @property
    def enabled(self) -> bool:
        return bool(self.settings.voice.enabled)

    def status(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "stt": {
                "available": self.stt.available,
                "model": self.settings.voice.whisper_model,
            },
            "tts": {
                "available": self.tts.available,
                "voice": self.settings.voice.piper_voice,
                "binary": self.tts.binary,
            },
        }

    async def transcribe(self, audio: bytes, *, suffix: str = ".ogg") -> Transcript:
        if not self.enabled:
            raise VoiceUnavailable("voice is disabled; set voice.enabled = true")
        return await self.stt.transcribe(audio, suffix=suffix)

    async def speak(self, text: str) -> bytes:
        if not self.enabled:
            raise VoiceUnavailable("voice is disabled; set voice.enabled = true")
        return await self.tts.speak(text)
