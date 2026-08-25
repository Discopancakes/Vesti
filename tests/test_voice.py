"""Voice: must degrade cleanly when the optional backends are absent."""

import pytest

from vesti.voice import SpeechToText, TextToSpeech, Voice, VoiceUnavailable


def test_status_reports_availability(settings):
    status = Voice(settings).status()
    assert status["enabled"] is False
    assert "available" in status["stt"] and "available" in status["tts"]
    assert status["stt"]["model"] == settings.voice.whisper_model


async def test_disabled_voice_refuses_with_a_useful_message(settings):
    voice = Voice(settings)
    with pytest.raises(VoiceUnavailable, match="voice.enabled"):
        await voice.transcribe(b"audio")
    with pytest.raises(VoiceUnavailable, match="voice.enabled"):
        await voice.speak("hello")


async def test_missing_whisper_names_the_install_command(settings, monkeypatch):
    settings.voice.enabled = True
    voice = Voice(settings)
    monkeypatch.setattr(SpeechToText, "available", property(lambda self: False))

    with pytest.raises(VoiceUnavailable) as excinfo:
        await voice.transcribe(b"not really audio")
    assert "vesti[voice]" in str(excinfo.value)


async def test_empty_text_synthesizes_nothing(settings):
    settings.voice.enabled = True
    # No backend needed: empty input short-circuits before loading a model.
    assert await Voice(settings).speak("   ") == b""


async def test_transcribe_uses_the_loaded_model(settings, monkeypatch):
    """Exercise the real code path with a stand-in whisper model."""
    settings.voice.enabled = True

    class FakeSegment:
        def __init__(self, text):
            self.text = text

    class FakeInfo:
        language = "en"
        duration = 2.5

    class FakeModel:
        def transcribe(self, path, **kwargs):
            assert path.endswith(".ogg")
            return [FakeSegment(" hello "), FakeSegment(" world ")], FakeInfo()

    voice = Voice(settings)
    monkeypatch.setattr(voice.stt, "_load", lambda: FakeModel())

    result = await voice.transcribe(b"fake audio bytes", suffix=".ogg")
    assert result.text == "hello world"
    assert result.language == "en" and result.duration == 2.5


async def test_tts_prefers_the_piper_binary(settings, monkeypatch, tmp_path):
    settings.voice.enabled = True
    voice = Voice(settings)

    called = {}

    async def fake_binary_speak(text):
        called["text"] = text
        return b"RIFF-fake-wav"

    monkeypatch.setattr(TextToSpeech, "binary", property(lambda self: "/usr/bin/piper"))
    monkeypatch.setattr(voice.tts, "_speak_binary", fake_binary_speak)

    assert await voice.speak("say this") == b"RIFF-fake-wav"
    assert called["text"] == "say this"
