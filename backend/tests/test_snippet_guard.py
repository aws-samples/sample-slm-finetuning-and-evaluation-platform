# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The time limit on a user-authored reward snippet.

A snippet of `while True: pass` passes every validation check and then runs
forever. The backend serves a request from a bounded pool of workers, so a handful
of such requests would take the whole backend down — no GPU, no bill, nothing to
notice it by.

A reward snippet runs in a child process (see sandbox_runner), so the deadline is
enforced by killing that child — which, unlike an exception injected into a thread,
works even when the snippet is wedged in a single C call.

These pin the behaviour at the call site the user actually reaches, the reward
dry run:
  * a hung snippet fails FAST, with a message that says what was stopped;
  * a hung LOAD is capped as well as a hung reward() — top-level snippet code runs
    before any row is scored;
  * a raise and a timeout stay distinguishable, because they are different bugs;
  * an honest snippet scores what it should, and still does so right after a hung
    one.
"""
import pytest

from app import snippet_guard as sg
from app.reward_functions import RewardError, try_reward


# --- the knob ------------------------------------------------------------------

def test_the_default_is_the_documented_one():
    assert sg.snippet_timeout_sec() == 5


def test_the_knob_is_env_overridable(monkeypatch):
    monkeypatch.setenv("SLM_SNIPPET_TIMEOUT_SEC", "12")
    assert sg.snippet_timeout_sec() == 12
    monkeypatch.setenv("SLM_SNIPPET_TIMEOUT_SEC", "not-a-number")
    assert sg.snippet_timeout_sec() == 5  # garbage falls back, never crashes


# --- the reward dry-run path (/api/reward-functions/try) ------------------------

def test_hung_reward_body_becomes_an_actionable_reward_error(monkeypatch):
    """RewardError → HTTP 400. The user gets told their snippet was stopped
    instead of the request hanging until the client gives up."""
    monkeypatch.setenv("SLM_SNIPPET_TIMEOUT_SEC", "1")
    snippet = "def reward(response, ground_truth):\n    while True:\n        pass\n"
    with pytest.raises(RewardError) as e:
        try_reward(snippet, "hello", "hello")
    assert "time limit" in str(e.value)


def test_hung_top_level_snippet_code_is_capped_too(monkeypatch):
    """Top-level snippet code runs at load time, before reward() is ever called —
    capping only the call would leave the load path hanging."""
    monkeypatch.setenv("SLM_SNIPPET_TIMEOUT_SEC", "1")
    snippet = (
        "while True:\n"
        "    pass\n"
        "\n"
        "def reward(response, ground_truth):\n"
        "    return 1.0\n"
    )
    with pytest.raises(RewardError) as e:
        try_reward(snippet, "hello", "hello")
    assert "time limit" in str(e.value)


def test_a_working_reward_is_unaffected():
    snippet = (
        "def reward(response, ground_truth):\n"
        "    return 1.0 if response.strip() == ground_truth.strip() else 0.0\n"
    )
    assert try_reward(snippet, "42", "42") == 1.0
    assert try_reward(snippet, "41", "42") == 0.0


def test_a_good_snippet_still_scores_right_after_a_hung_one(monkeypatch):
    """A stopped snippet leaves nothing behind in the caller: the next dry runs on
    the same worker score as if it had never run."""
    monkeypatch.setenv("SLM_SNIPPET_TIMEOUT_SEC", "1")
    with pytest.raises(RewardError):
        try_reward("def reward(response, ground_truth):\n    while True:\n        pass\n",
                   "a", "a")
    good = "def reward(response, ground_truth):\n    return 0.75\n"
    for _ in range(5):
        assert try_reward(good, "a", "b") == 0.75


def test_a_raising_reward_still_reads_as_a_snippet_bug_not_a_timeout():
    """The cap must not blur the two diagnoses — a raise is the user's logic, a
    timeout is the user's loop, and the messages have to stay distinguishable."""
    snippet = "def reward(response, ground_truth):\n    raise ValueError('boom')\n"
    with pytest.raises(RewardError) as e:
        try_reward(snippet, "a", "b")
    assert "boom" in str(e.value) and "time limit" not in str(e.value)
