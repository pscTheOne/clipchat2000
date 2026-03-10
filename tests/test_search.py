"""Tests for search.py — recency penalty and result sorting logic."""

from datetime import datetime, timezone, timedelta

from search import _recency_penalty


# --- Recency penalty ---

def test_recency_penalty_none():
    """No last_played_at → no penalty."""
    assert _recency_penalty(None, weight=0.4, decay_minutes=30) == 0.0


def test_recency_penalty_zero_weight():
    """Zero weight → no penalty even if recently played."""
    now = datetime.now(timezone.utc)
    assert _recency_penalty(now, weight=0.0, decay_minutes=30) == 0.0


def test_recency_penalty_just_played():
    """Just played → full penalty."""
    now = datetime.now(timezone.utc)
    penalty = _recency_penalty(now, weight=0.4, decay_minutes=30)
    assert 0.35 < penalty <= 0.4  # Close to full weight


def test_recency_penalty_decays():
    """Penalty should decrease over time."""
    now = datetime.now(timezone.utc)
    recent = now - timedelta(minutes=5)
    older = now - timedelta(minutes=20)

    p_recent = _recency_penalty(recent, weight=0.4, decay_minutes=30)
    p_older = _recency_penalty(older, weight=0.4, decay_minutes=30)
    assert p_recent > p_older > 0.0


def test_recency_penalty_expired():
    """Past the decay window → no penalty."""
    old = datetime.now(timezone.utc) - timedelta(minutes=60)
    assert _recency_penalty(old, weight=0.4, decay_minutes=30) == 0.0


def test_recency_penalty_exactly_at_decay():
    """At exactly the decay boundary → no penalty."""
    old = datetime.now(timezone.utc) - timedelta(minutes=30)
    # Might be 0 or very close to 0 depending on timing
    penalty = _recency_penalty(old, weight=0.4, decay_minutes=30)
    assert penalty < 0.01


def test_recency_penalty_halfway():
    """Halfway through decay → ~half penalty."""
    halfway = datetime.now(timezone.utc) - timedelta(minutes=15)
    penalty = _recency_penalty(halfway, weight=0.4, decay_minutes=30)
    assert 0.15 < penalty < 0.25  # ~0.2 expected


def test_recency_penalty_negative_weight():
    """Negative weight → no penalty."""
    now = datetime.now(timezone.utc)
    assert _recency_penalty(now, weight=-0.1, decay_minutes=30) == 0.0
