"""Tests for state_machine.py — state transitions."""

import asyncio
import pytest

from state_machine import State, ClipStateMachine


@pytest.fixture
def sm():
    return ClipStateMachine()


# --- Initial state ---

def test_initial_state(sm):
    assert sm.state == State.IDLE


# --- Happy path transitions ---

@pytest.mark.asyncio
async def test_idle_to_listening(sm):
    await sm.speech_started()
    assert sm.state == State.LISTENING


@pytest.mark.asyncio
async def test_listening_to_thinking(sm):
    await sm.speech_started()
    await sm.speech_ended()
    assert sm.state == State.THINKING


@pytest.mark.asyncio
async def test_thinking_to_responding(sm):
    await sm.speech_started()
    await sm.speech_ended()
    await sm.response_ready()
    assert sm.state == State.RESPONDING


@pytest.mark.asyncio
async def test_responding_to_idle(sm):
    await sm.speech_started()
    await sm.speech_ended()
    await sm.response_ready()
    await sm.clip_ended()
    assert sm.state == State.IDLE


@pytest.mark.asyncio
async def test_full_cycle(sm):
    """Complete conversation cycle: IDLE → LISTENING → THINKING → RESPONDING → IDLE."""
    assert sm.state == State.IDLE
    await sm.speech_started()
    assert sm.state == State.LISTENING
    await sm.speech_ended()
    assert sm.state == State.THINKING
    await sm.response_ready()
    assert sm.state == State.RESPONDING
    await sm.clip_ended()
    assert sm.state == State.IDLE


# --- Interrupts ---

@pytest.mark.asyncio
async def test_interrupt_during_responding(sm):
    """Speech during RESPONDING should interrupt to LISTENING."""
    await sm.speech_started()
    await sm.speech_ended()
    await sm.response_ready()
    assert sm.state == State.RESPONDING

    await sm.speech_started()
    assert sm.state == State.LISTENING


@pytest.mark.asyncio
async def test_interrupt_during_thinking(sm):
    """Speech during THINKING should go to LISTENING."""
    await sm.speech_started()
    await sm.speech_ended()
    assert sm.state == State.THINKING

    await sm.speech_started()
    assert sm.state == State.LISTENING


# --- No-op transitions ---

@pytest.mark.asyncio
async def test_speech_ended_when_idle_is_noop(sm):
    """speech_ended should only transition from LISTENING."""
    assert sm.state == State.IDLE
    await sm.speech_ended()
    assert sm.state == State.IDLE


@pytest.mark.asyncio
async def test_clip_ended_when_not_responding_is_noop(sm):
    """clip_ended should only transition from RESPONDING."""
    assert sm.state == State.IDLE
    await sm.clip_ended()
    assert sm.state == State.IDLE


@pytest.mark.asyncio
async def test_same_state_transition_is_noop(sm):
    """Transitioning to the same state shouldn't notify."""
    await sm.speech_started()
    assert sm.state == State.LISTENING
    # Second speech_started should be a no-op (already LISTENING)
    await sm.speech_started()
    assert sm.state == State.LISTENING


# --- State change notification ---

@pytest.mark.asyncio
async def test_wait_for_state_change(sm):
    """wait_for_state_change should return when state changes."""
    async def change_state():
        await asyncio.sleep(0.01)
        await sm.speech_started()

    asyncio.create_task(change_state())
    state = await asyncio.wait_for(sm.wait_for_state_change(), timeout=1.0)
    assert state == State.LISTENING


@pytest.mark.asyncio
async def test_notify_state_change(sm):
    """Manual notification should unblock wait_for_state_change."""
    async def notify():
        await asyncio.sleep(0.01)
        sm.notify_state_change()

    asyncio.create_task(notify())
    await asyncio.wait_for(sm.wait_for_state_change(), timeout=1.0)
    # Should not hang — notification unblocks it
