# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Best-effort denoising updates for asynchronous media jobs."""

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm_omni.diffusion.request import OmniDiffusionRequest

logger = init_logger(__name__)

# One forward may serve multiple jobs at the same denoising step.
ProgressCallback = Callable[[tuple[str, ...], int], None]
_sender: ContextVar[ProgressCallback | None] = ContextVar("progress_sender", default=None)


@dataclass
class _ProgressScope:
    total_steps: int | None
    completed_steps: int = 0


_scope: ContextVar[_ProgressScope | None] = ContextVar("denoise_progress_scope", default=None)


@contextmanager
def progress_transport(sender: ProgressCallback | None) -> Iterator[None]:
    """Only the replying worker binds a sender for this execution."""
    token = _sender.set(sender)
    try:
        yield
    finally:
        _sender.reset(token)


@contextmanager
def denoise_progress_scope(total_steps: int | None) -> Iterator[None]:
    """Aggregate progress across multiple denoising loops in one forward.

    Pass ``None`` (or ``<= 0``) when total steps cannot be known upfront so
    local per-chunk or per-stage bars do not report premature percentages.
    """
    token = _scope.set(_ProgressScope(total_steps=total_steps))
    try:
        yield
    finally:
        _scope.reset(token)


@dataclass
class ProgressReporter:
    request_ids: tuple[str, ...]
    send: ProgressCallback
    last_percent: int = 0
    last_time: float = 0.0

    @classmethod
    def for_batch(cls, requests: list["OmniDiffusionRequest"]) -> "ProgressReporter | None":
        sender = _sender.get()
        if sender is None:
            return None
        ids = tuple(req.request_id for req in requests if req.sampling_params.emit_request_lifecycle)
        return cls(ids, sender) if ids else None

    def advance_bar(self, delta: int, *, bar_completed: int, bar_total: int | None) -> None:
        scope = _scope.get()
        if scope is not None:
            scope.completed_steps += delta
            if scope.total_steps and scope.total_steps > 0:
                self.update(scope.completed_steps, scope.total_steps)
            return
        if bar_total and bar_total > 0:
            self.update(bar_completed, bar_total)

    def update(self, step: int, total: int) -> None:
        if total <= 0:
            return
        # Only the API can mark a job complete, after saving the output.
        percent = min(99, int(step * 100 // total))
        if percent - self.last_percent < 5:
            return
        now = time.monotonic()
        if self.last_percent and now - self.last_time < 0.2:
            return
        self.last_percent, self.last_time = percent, now
        try:
            self.send(self.request_ids, percent)
        except Exception:
            logger.warning_once("Failed to deliver diffusion progress")
