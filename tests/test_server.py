"""Tests for server.py — emoji stripping, hallucination detection."""

from server import _strip_emojis, _is_whisper_hallucination


# --- Emoji stripping ---

def test_strip_emojis_basic():
    assert _strip_emojis("Hello world") == "Hello world"


def test_strip_emojis_with_emojis():
    assert _strip_emojis("Hello 😀 world 🎉") == "Hello  world"


def test_strip_emojis_only_emojis():
    assert _strip_emojis("😀🎉🔥") == ""


def test_strip_emojis_empty():
    assert _strip_emojis("") == ""


def test_strip_emojis_preserves_punctuation():
    assert _strip_emojis("Hello! How are you?") == "Hello! How are you?"


# --- Whisper hallucination detection ---

def test_hallucination_thank_you():
    assert _is_whisper_hallucination("Thank you.") is True
    assert _is_whisper_hallucination("thank you") is True
    assert _is_whisper_hallucination("THANK YOU") is True


def test_hallucination_thanks_for_watching():
    assert _is_whisper_hallucination("Thanks for watching.") is True
    assert _is_whisper_hallucination("Thank you for watching") is True


def test_hallucination_the_end():
    assert _is_whisper_hallucination("The end.") is True


def test_hallucination_you():
    assert _is_whisper_hallucination("You") is True
    assert _is_whisper_hallucination("you.") is True


def test_hallucination_with_exclamation():
    """Exclamation marks are stripped before checking."""
    assert _is_whisper_hallucination("Thank you!") is True


def test_not_hallucination():
    assert _is_whisper_hallucination("I had a great day") is False
    assert _is_whisper_hallucination("Thank you for your help with the project") is False
    assert _is_whisper_hallucination("What are you doing?") is False


def test_not_hallucination_empty():
    # Empty/whitespace should not be a hallucination (separate check in pipeline)
    assert _is_whisper_hallucination("") is False
    assert _is_whisper_hallucination("   ") is False
