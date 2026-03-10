"""
ClipChat2000 — Clip State Machine.

States:
    IDLE        → waiting for user
    LISTENING   → user is speaking
    THINKING    → pipeline processing
    RESPONDING  → playing matched clip

Transitions:
    IDLE ──speech_started──→ LISTENING
    LISTENING ──speech_ended──→ THINKING
    THINKING ──response_ready──→ RESPONDING
    RESPONDING ──clip_ends──→ IDLE
    Any state ──speech_started──→ LISTENING (interrupt)
"""

import asyncio
import enum
import logging

logger = logging.getLogger(__name__)


class State(enum.Enum):
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    RESPONDING = "responding"


class ClipStateMachine:
    """Async event-driven state machine for clip playback."""

    def __init__(self):
        self._state = State.IDLE
        self._state_changed = asyncio.Event()
        self._state_changed.set()  # Trigger initial clip selection
        self._lock = asyncio.Lock()

    @property
    def state(self) -> State:
        return self._state

    async def transition(self, new_state: State) -> None:
        """Transition to a new state, notifying listeners."""
        async with self._lock:
            old = self._state
            if old == new_state:
                return
            self._state = new_state
            logger.info("State: %s → %s", old.value, new_state.value)
            self._state_changed.set()

    async def speech_started(self) -> None:
        """User started speaking — interrupt anything and go to LISTENING."""
        await self.transition(State.LISTENING)

    async def speech_ended(self) -> None:
        """User stopped speaking — start processing."""
        if self._state == State.LISTENING:
            await self.transition(State.THINKING)

    async def response_ready(self) -> None:
        """Pipeline produced a response — play it."""
        await self.transition(State.RESPONDING)

    async def clip_ended(self) -> None:
        """A response clip finished playing — back to idle."""
        if self._state == State.RESPONDING:
            await self.transition(State.IDLE)

    async def wait_for_state_change(self) -> State:
        """Wait until state changes, then return the new state."""
        self._state_changed.clear()
        await self._state_changed.wait()
        return self._state

    def notify_state_change(self) -> None:
        """Force a state change notification (e.g., to interrupt current clip)."""
        self._state_changed.set()
