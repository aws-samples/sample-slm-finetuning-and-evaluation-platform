# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The time limit on the dry run of a user-authored reward snippet.

A snippet whose reward() is `while True: pass` passes every validation check and
then runs forever. FastAPI serves sync handlers from a bounded worker pool, so a
handful of such requests would exhaust the pool and stop the whole backend
answering, with no GPU and no bill to notice it by. So a dry run has a deadline.

Snippets run in a child process (`sandbox_runner`), and killing a child process at a
deadline is unconditional: it does not care whether the snippet is between
bytecodes, wedged in a C frame, or ignoring exceptions. What lives here is what that
deadline is set FROM.

The knob is seconds; 0 disables the cap.
"""
from __future__ import annotations

import os


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def snippet_timeout_sec() -> int:
    """One dry run of a reward snippet against ONE sample - the deadline for
    POST /api/reward-functions/try. Generous for any honest scoring function (string
    ops over a few KB), instant for a hung one.
    """
    return _int_env("SLM_SNIPPET_TIMEOUT_SEC", 5)
