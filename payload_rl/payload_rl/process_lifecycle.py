"""Process-level shutdown helpers shared by ROS entry points.

Terminal closure sends SIGHUP, and service managers commonly send SIGTERM.  Python's
default action exits immediately, skipping application ``finally`` blocks.  Convert
those signals into a threading event so the main loop can run its normal cleanup.
"""
from __future__ import annotations

import signal
from typing import Dict, MutableMapping, Tuple


_GRACEFUL_SIGNALS = (signal.SIGHUP, signal.SIGTERM)


def install_graceful_shutdown_handlers(
        stop_event) -> Tuple[Dict[int, object], MutableMapping[str, int | None]]:
    """Install main-thread handlers that request, rather than force, shutdown.

    Returns the previous handlers and mutable state containing the most recently
    received signal.  Call :func:`restore_signal_handlers` after cleanup completes.
    """
    previous: Dict[int, object] = {}
    state: MutableMapping[str, int | None] = {"signal": None}

    def request_shutdown(signum, _frame) -> None:
        state["signal"] = int(signum)
        stop_event.set()

    for signum in _GRACEFUL_SIGNALS:
        previous[signum] = signal.getsignal(signum)
        signal.signal(signum, request_shutdown)
    return previous, state


def restore_signal_handlers(previous: Dict[int, object]) -> None:
    """Restore handlers captured by :func:`install_graceful_shutdown_handlers`."""
    for signum, handler in previous.items():
        signal.signal(signum, handler)
