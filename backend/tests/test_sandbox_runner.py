# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The reward snippet sandbox — the process boundary, not the allowlist.

A user's reward snippet is untrusted code. A syntax-tree allowlist and a restricted
`__builtins__` are not a boundary by themselves: CPython hands a pure-Python frame
routes back to the real interpreter that a static pass cannot see — introspection
attributes that carry no underscore, and a private name carried inside a string
that is only interpreted at run time. So the snippet does not run in the backend's
process at all. It runs in a short-lived child interpreter that holds no credentials.

These tests pin the properties that make that true, and they are deliberately
written to fail if the mechanism is removed rather than merely if it is renamed:

  * the child's environment carries no credentials — asserted on the exact dict
    handed to Popen, with a canary secret planted in the parent, and once more
    from the inside by a snippet that is handed the real `os` on purpose;
  * the child is really another process, proven by killing it two ways (a memory
    bomb and a deadline) and watching the parent survive and report;
  * the batch contract holds: N pairs in, N scores out, in order, and one raising
    sample does not become a confident zero for the rest;
  * a snippet's own `print()` cannot corrupt the result the parent parses;
  * the syntax-tree layer, kept as defence in depth, names the known escape SHAPES;
  * the parent is non-dumpable before the spawn, so a same-uid child is refused
    when it opens /proc/<ppid>/environ — the parent's initial environment block,
    AWS_* credentials included — and nothing the snippet starts outlives the run:
    the child's whole process group is killed and fork() fails inside the child;
  * once the snippet runs the child can open nothing — no file, no directory
    listing, no socket, no pipe — while an honest snippet, whose modules were
    loaded before, scores as it did.
"""
import os
import subprocess
import sys
import textwrap
import time

import pytest

from app import sandbox_runner as sr
from app.reward_functions import RewardError, try_reward, validate_snippet

GOOD = ("def reward(response, ground_truth):\n"
        "    return 1.0 if response == ground_truth else 0.0\n")


# --- the credential boundary ---------------------------------------------------

def test_the_child_environment_carries_no_credentials(monkeypatch):
    """The property the whole design rests on: even a COMPLETE escape inside the
    child finds nothing to assume. Asserted on the dict Popen is handed, so it holds
    regardless of what the snippet manages to do once it is running."""
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "canary-secret")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "canary-token")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIACANARY")
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setenv("SLM_HF_SECRET_NAME", "canary-secret-name")
    monkeypatch.setenv("SLM_S3_BUCKET", "canary-bucket")

    env = sr._child_env()

    joined = "\n".join(f"{k}={v}" for k, v in env.items())
    assert "canary" not in joined and "AKIACANARY" not in joined
    for leaked in ("AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_ACCESS_KEY_ID",
                   "AWS_REGION", "SLM_HF_SECRET_NAME", "SLM_S3_BUCKET"):
        assert leaked not in env
    # ...and the positive half: nothing to fall back to on a non-Lambda host.
    assert env["AWS_EC2_METADATA_DISABLED"] == "true"
    assert env["HOME"] == "/nonexistent"
    assert env["AWS_SHARED_CREDENTIALS_FILE"] == "/dev/null"
    assert env["AWS_CONFIG_FILE"] == "/dev/null"


def test_the_environment_is_an_allowlist_not_a_blocklist(monkeypatch):
    """A blocklist has to be updated the day someone introduces a new secret-bearing
    variable, and the day it is not is the day the sandbox leaks one. So an unknown
    variable must be dropped WITHOUT anyone having named it."""
    monkeypatch.setenv("TOTALLY_NEW_SERVICE_PASSWORD", "hunter2")
    assert "TOTALLY_NEW_SERVICE_PASSWORD" not in sr._child_env()


def test_the_child_runs_isolated_so_it_cannot_import_the_platform(monkeypatch):
    """`-I` ignores PYTHONPATH/PYTHONHOME, skips user site-packages and (3.11+) does
    not prepend the script's directory to sys.path — so an escaped snippet cannot
    import the backend's own modules by name. The child needs no sys.path: it loads
    the scoring mirror by absolute path."""
    seen = {}
    real_popen = subprocess.Popen

    def spy(argv, **kw):
        seen["argv"] = list(argv)
        return real_popen(argv, **kw)

    monkeypatch.setattr(sr.subprocess, "Popen", spy)
    sr.run_snippet(GOOD, [("a", "a")], timeout=20)
    assert "-I" in seen["argv"]
    assert seen["argv"][-1].endswith("sandbox_runner.py")


# --- it really is another process ----------------------------------------------

def test_a_memory_bomb_kills_the_child_and_not_the_backend():
    """Proof of out-of-process execution that does not require writing an escape: a
    10 GiB allocation. In-process this would have taken the whole backend down
    (or been OOM-killed by it); here the child dies alone and the parent reports a
    snippet fault."""
    out = sr.run_snippet("BOOM = 'a' * (10 ** 10)\n"
                         "def reward(response, ground_truth):\n"
                         "    return 1.0\n",
                         [("a", "a")], timeout=30)
    assert not out.timed_out
    assert not out.results
    # ...and it says WHAT went wrong. `str(MemoryError())` is the empty string, so
    # a naive f"{e}" reports "failed to load: " and the user learns nothing about
    # the one snippet fault they are most likely to hit here.
    assert "MemoryError" in out.load_error


def test_a_hung_snippet_is_killed_at_the_deadline():
    """The deadline holds even when the snippet never returns to a bytecode
    boundary, because the parent kills the process rather than asking it to raise."""
    t0 = time.monotonic()
    out = sr.run_snippet("def reward(response, ground_truth):\n"
                         "    while True:\n"
                         "        pass\n",
                         [("a", "a")], timeout=2)
    elapsed = time.monotonic() - t0
    assert out.timed_out
    assert 2 <= elapsed < 12  # killed near the deadline, not at a multiple of it
    assert not out.results


def test_a_hang_inside_a_single_c_call_is_also_killed():
    """A limit that an in-thread watchdog cannot hold: an injected exception lands
    only between bytecodes, so catastrophic backtracking inside `re` outruns it.
    A killed process does not care where the snippet is."""
    snippet = (
        "import re\n"
        "def reward(response, ground_truth):\n"
        "    return 1.0 if re.match(r'(a+)+$', 'a' * 60 + 'b') else 0.0\n"
    )
    out = sr.run_snippet(snippet, [("a", "a")], timeout=2)
    assert out.timed_out


def test_a_hung_load_is_capped_too():
    """Top-level snippet code runs before reward() is ever called, so capping only
    the call would leave the load path hanging."""
    out = sr.run_snippet("while True:\n    pass\n\n" + GOOD, [("a", "a")], timeout=2)
    assert out.timed_out


# --- the batch contract --------------------------------------------------------

def test_the_whole_batch_is_one_spawn_and_keeps_input_order(monkeypatch):
    """The reward Lambda scores a whole rollout batch per invocation. One process
    for the batch is the difference between a usable scorer and a process-per-row
    that would cost more than the scoring."""
    spawns = []
    real_popen = subprocess.Popen
    monkeypatch.setattr(sr.subprocess, "Popen",
                        lambda argv, **kw: (spawns.append(1),
                                            real_popen(argv, **kw))[1])
    pairs = [("a", "a"), ("b", "x"), ("c", "c"), ("d", "y")]
    out = sr.run_snippet(GOOD, pairs, timeout=30)
    assert len(spawns) == 1
    assert [r["score"] for r in out.results] == [1.0, 0.0, 1.0, 0.0]


def test_one_raising_sample_is_reported_and_the_rest_still_score():
    """A raising sample must not become a confident zero for the whole batch — the
    caller counts it as a row error and keeps the other rows' real scores."""
    snippet = ("def reward(response, ground_truth):\n"
               "    if response == 'boom':\n"
               "        raise ValueError('kaboom')\n"
               "    return 1.0\n")
    out = sr.run_snippet(snippet, [("ok", "ok"), ("boom", "x"), ("ok", "ok")],
                         timeout=30)
    assert out.load_error is None
    assert out.results[0] == {"score": 1.0}
    assert "kaboom" in out.results[1]["error"]
    assert out.results[2] == {"score": 1.0}


def test_a_sample_that_exits_the_interpreter_does_not_void_the_batch():
    """`raise SystemExit` (or a bare `exit()`) is not an Exception, so a per-sample
    `except Exception` would let it unwind the child — which sends NO result object
    and loses every row already scored. The child is disposable; the batch is not."""
    snippet = ("def reward(response, ground_truth):\n"
               "    if response == 'bye':\n"
               "        raise SystemExit(3)\n"
               "    return 1.0\n")
    out = sr.run_snippet(snippet, [("ok", "ok"), ("bye", ""), ("ok", "ok")], timeout=30)
    assert out.load_error is None
    assert [r.get("score") for r in out.results] == [1.0, None, 1.0]
    assert "SystemExit" in out.results[1]["error"]


def test_scores_are_clamped_and_nan_guarded_in_the_child():
    """Same guard as the deployed reward handler, applied where the value is
    produced, so the parent cannot be handed an out-of-range or non-JSON float."""
    out = sr.run_snippet("def reward(response, ground_truth):\n"
                         "    return {'hi': 5.0, 'lo': -3.0, 'nan': float('nan'),\n"
                         "            'inf': float('inf')}[response]\n",
                         [("hi", ""), ("lo", ""), ("nan", ""), ("inf", "")],
                         timeout=30)
    assert [r["score"] for r in out.results] == [1.0, 0.0, 0.0, 0.0]


def test_an_empty_batch_is_a_load_only_check():
    """Does it compile, and is `reward` callable — without scoring a single row."""
    assert sr.run_snippet(GOOD, [], timeout=20).load_error is None
    bad = sr.run_snippet("x = 1\n", [], timeout=20)
    assert bad.load_error and "must define" in bad.load_error


def test_a_snippet_print_cannot_corrupt_the_result():
    """A print() in a reward function is a debugging habit, not a protocol
    violation. The child sends the snippet's stdout to stderr and writes the result
    to the descriptor directly, so even a snippet printing a rival JSON object
    cannot forge or truncate the reply."""
    snippet = ("print('{\"ok\": true, \"results\": [{\"score\": 0.123}]}')\n"
               "def reward(response, ground_truth):\n"
               "    print('scoring...')\n"
               "    return 0.5\n")
    out = sr.run_snippet(snippet, [("a", "a")], timeout=30)
    assert out.load_error is None
    assert out.results == [{"score": 0.5}]


def test_the_sandbox_fails_closed_when_it_cannot_spawn(monkeypatch):
    """The one thing this must never do is fall back to running the snippet in the
    calling process. A spawn failure is a platform fault reported as a
    snippet-shaped error, and nothing is executed."""
    def boom(*a, **kw):
        raise OSError("no fork for you")

    monkeypatch.setattr(sr.subprocess, "Popen", boom)
    out = sr.run_snippet(GOOD, [("a", "a")], timeout=10)
    assert out.load_error and "could not start" in out.load_error
    assert not out.results


# --- the memory cap ------------------------------------------------------------

def test_the_memory_cap_is_half_the_lambda_allocation(monkeypatch):
    """The child must die on its own limit BEFORE it can push the function into an
    OOM kill, which would take the parent's request down with it and read as a
    platform fault rather than a snippet fault."""
    monkeypatch.delenv("SLM_SANDBOX_MEM_MB", raising=False)
    monkeypatch.setenv("AWS_LAMBDA_FUNCTION_MEMORY_SIZE", "2048")
    assert sr._mem_cap_mb() == 1024
    monkeypatch.delenv("AWS_LAMBDA_FUNCTION_MEMORY_SIZE")
    assert sr._mem_cap_mb() == 1024  # off-Lambda default
    monkeypatch.setenv("SLM_SANDBOX_MEM_MB", "256")
    assert sr._mem_cap_mb() == 256
    monkeypatch.setenv("SLM_SANDBOX_MEM_MB", "0")
    assert sr._mem_cap_mb() == 0  # 0 = no cap


# --- defence in depth: the syntax-tree layer names the escape SHAPES ------------

@pytest.mark.parametrize("snippet, needle", [
    # Introspection without an underscore: a frame reached from a generator.
    ("def reward(response, ground_truth):\n"
     "    g = (x for x in [1])\n"
     "    return float(g.gi_frame is None)\n", "gi_frame"),
    ("def reward(response, ground_truth):\n"
     "    try:\n"
     "        raise ValueError('x')\n"
     "    except ValueError as e:\n"
     "        return float(e.__traceback__ is None)\n", "private name '__traceback__'"),
    # A private name carried in a string literal — no such name, and no dot, in
    # the syntax tree.
    ("def reward(response, ground_truth):\n"
     "    return float('{0.__class__}'.format(response) == '')\n", "'__'"),
    ("def reward(response, ground_truth):\n"
     "    return float(response['__class__'] is None)\n", "'__'"),
    # A type's method-resolution list: no underscore, and it ends in a class the
    # snippet was not given.
    ("def reward(response, ground_truth):\n"
     "    return float(len(str.mro()))\n", "(mro)"),
    ("def reward(response, ground_truth):\n"
     "    kinds = bool.mro\n"
     "    return 1.0\n", "(mro)"),
    # A match statement, whole: the keyword of a class pattern reads an attribute
    # that stands in the syntax tree as a plain string, seen by no rule of the walk.
    ("def reward(response, ground_truth):\n"
     "    match response:\n"
     "        case str(real=r):\n"
     "            return 1.0\n"
     "    return 0.0\n", "match statement"),
    ("def reward(response, ground_truth):\n"
     "    match response == ground_truth:\n"
     "        case True:\n"
     "            return 1.0\n"
     "    return 0.0\n", "match statement"),
])
def test_the_known_escape_shapes_are_named_back_to_the_author(snippet, needle):
    """Defence in depth AND ergonomics: the boundary is the process, but an author
    who writes one of these deserves to be told which construct was refused rather
    than to watch a subprocess die."""
    with pytest.raises(RewardError) as e:
        validate_snippet(snippet)
    assert needle in str(e.value)


def test_a_plain_if_chain_in_a_match_statements_place_scores():
    """What the refusal of `match` asks of an author: the same decision, written
    with if/elif."""
    snippet = (
        "def reward(response, ground_truth):\n"
        "    kind = 'number' if response.strip().isdigit() else 'text'\n"
        "    if kind == 'number':\n"
        "        return 1.0 if response.strip() == ground_truth.strip() else 0.0\n"
        "    elif kind == 'text':\n"
        "        return 0.5 if response.lower() == ground_truth.lower() else 0.0\n"
        "    else:\n"
        "        return 0.0\n")
    validate_snippet(snippet)  # must not raise
    assert try_reward(snippet, " 42 ", "42") == 1.0
    assert try_reward(snippet, "Yes", "yes") == 0.5


def test_ordinary_snippets_still_validate_and_score():
    """The hardening must not cost the honest case. A docstring may still describe
    dunder machinery in prose, and f-strings replace the .format() the literal rule
    makes awkward."""
    snippet = (
        "def reward(response, ground_truth):\n"
        '    """Exact match. Not a __main__ trick, just prose."""\n'
        "    import re\n"
        "    a = re.sub(r'\\s+', ' ', response).strip()\n"
        "    b = re.sub(r'\\s+', ' ', ground_truth).strip()\n"
        "    note = f'compared {len(a)} chars'\n"
        "    return 1.0 if a == b and note else 0.0\n"
    )
    validate_snippet(snippet)  # must not raise
    assert try_reward(snippet, "  42 ", "42") == 1.0
    assert try_reward(snippet, "41", "42") == 0.0


def test_scoring_is_importable_and_prebound_in_the_child():
    """Parity with the deployed reward Lambda, where scoring.py is packaged flat —
    a snippet written on the reward page must work here whether or not it imported
    it. Proven through the child, which loads the mirror by path rather than
    importing the `app` package."""
    imported = ("import scoring\n"
                "def reward(response, ground_truth):\n"
                "    return scoring.score('exact_match', response, ground_truth)\n")
    prebound = ("def reward(response, ground_truth):\n"
                "    return scoring.score('exact_match', response, ground_truth)\n")
    assert try_reward(imported, "42", "42") == 1.0
    assert try_reward(prebound, "42", "42") == 1.0


def test_allowlisted_import_is_a_readonly_facade_not_the_real_module():
    """The child's import hook must hand back a `_SafeModule` façade, never the live
    module — a live module carries private aliases to its own imports that are a
    doorway straight back into the interpreter. Even if a snippet defeated
    validate_snippet, the façade exposes only the allowlisted names and refuses
    everything else, dunders included."""
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "scoring", str(Path(__file__).resolve().parents[1]
                       / "app" / "reward_templates" / "scoring.py"))
    scoring_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scoring_mod)

    ns = sr.sandbox_globals(scoring_mod)
    imp = ns["__builtins__"]["__import__"]
    coll = imp("collections")
    assert type(coll).__name__ == "_SafeModule"          # not the real module
    assert coll.Counter is __import__("collections").Counter  # allowed name works
    for edge in ("_sys", "__class__", "__dict__", "abc", "sys"):
        with pytest.raises(AttributeError):
            getattr(coll, edge)                          # no interpreter edge
    # the directly-bound `scoring` global is a façade too, not the live module.
    assert type(ns["scoring"]).__name__ == "_SafeModule"
    with pytest.raises(AttributeError):
        ns["scoring"].re                                 # scoring.re would be live `re`
    # a submodule path is refused outright.
    with pytest.raises(ImportError):
        imp("collections.abc")


# --- the parent is hidden from the child; nothing outlives the run ---------------
#
# A child without credentials in its own environment is one half. On Linux a
# same-uid process may read /proc/<pid>/environ, maps, mem and the fd table of any
# DUMPABLE process of that uid — the kernel checks the dumpable flag, not just the
# uid — so a child that defeated the namespace guards could read the parent's
# initial environment (under Lambda: the function's AWS_* credentials) one open()
# away. And a plain proc.kill() leaves a fork()ed grandchild alive. These tests pin
# the three closures: non-dumpable before the spawn, the whole group killed, fork()
# refused.

LINUX = sys.platform.startswith("linux")

# Exit 13 = PermissionError reading the PARENT's environment, 0 = it was readable.
_PROBE_READS_PARENT_ENVIRON = (
    "import os, sys\n"
    "try:\n"
    "    open(f'/proc/{os.getppid()}/environ', 'rb').read()\n"
    "except PermissionError:\n"
    "    sys.exit(13)\n"
    "sys.exit(0)\n")


def _popen_with_program(program_argv):
    """A Popen stand-in that keeps EVERY keyword run_snippet passes (env, pipes, cwd,
    close_fds, start_new_session) and swaps only the program, so the probe is
    spawned exactly the way the sandbox child is — and records what it saw."""
    seen: dict = {}
    real = subprocess.Popen

    def spy(argv, **kw):
        seen["argv"], seen["kw"] = list(argv), dict(kw)
        seen["dumpable_at_spawn"] = sr._prctl(sr._PR_GET_DUMPABLE)
        proc = real(program_argv or argv, **kw)
        seen["proc"] = proc
        return proc

    return spy, seen


def _leaky_child_program(limits: bool = False) -> str:
    """The REAL sandbox child (`_run_child`, the by-path scoring load, the stdin
    protocol) with its namespace guards DEFEATED on purpose — the snippet is handed
    the genuine `os`, `socket` and `time`. That is the shape of a complete escape,
    so what these tests pin is what holds WITHOUT the guards that the module says
    are not a boundary. With `limits` False the child's own limits are switched off
    as well (the fork guard, the descriptor limit), to pin the PARENT's half alone;
    with `limits` True they stay, to pin what the kernel refuses an escaped snippet."""
    limits_off = "" if limits else "mod._apply_limits = lambda *a, **k: None"
    return textwrap.dedent(f"""
        import importlib.util, os, socket, time
        spec = importlib.util.spec_from_file_location("sandbox_runner", {str(sr._THIS_FILE)!r})
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        real = mod.sandbox_globals
        def leaky(scoring_mod):
            ns = real(scoring_mod)
            ns["os"], ns["socket"], ns["time"] = os, socket, time
            return ns
        mod.sandbox_globals = leaky
        {limits_off}
        mod._run_child()
    """)


def _forking_snippet(pidfile, then: str) -> str:
    """reward() forks a sleeper that records its pid and then drops the inherited
    pipes. The pid goes to disk BEFORE the pipes close, so the parent's read cannot
    see EOF — and run_snippet cannot return — until the file exists."""
    return (
        "def reward(response, ground_truth):\n"
        "    pid = os.fork()\n"
        "    if pid == 0:\n"
        f"        fd = os.open({str(pidfile)!r}, os.O_WRONLY | os.O_CREAT, 0o600)\n"
        "        os.write(fd, str(os.getpid()).encode())\n"
        "        os.close(fd)\n"
        "        os.closerange(0, 3)\n"
        "        time.sleep(300)\n"
        "        os._exit(0)\n"
        f"    {then}\n")


def _wait_for_pid(pidfile, wait_s: float = 10.0) -> int:
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        try:
            text = pidfile.read_text().strip()
            if text:
                return int(text)
        except FileNotFoundError:
            pass
        time.sleep(0.02)
    raise AssertionError("the grandchild never recorded its pid")


def _dead(pid: int, wait_s: float = 5.0) -> bool:
    """Gone, or a zombie waiting on its reaper (SIGKILL already landed)."""
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        try:
            with open(f"/proc/{pid}/status") as fh:
                state = next((ln.split(":", 1)[1] for ln in fh if ln.startswith("State:")), "")
        except (FileNotFoundError, ProcessLookupError):
            # the process can exit between the open and the read; the read then
            # raises "No such process", and that is gone too
            return True
        if state.strip()[:1] in ("Z", "X"):
            return True
        time.sleep(0.02)
    return False


def _reap(pid: int) -> None:
    try:
        os.kill(pid, 9)
    except OSError:
        pass


def test_an_escaped_snippet_finds_no_credential_in_its_own_environment(monkeypatch):
    """The first test reads the dict that Popen is handed; this one asks from the
    INSIDE. Guards defeated (the leaky child program): reward() holds the real `os`
    and answers whether a variable of that name stands in the child's environment.
    The values planted in the parent are made up. The last row is the control — a
    variable the child does carry — so a probe that could see nothing would fail."""
    planted = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN",
               "SLM_S3_BUCKET", "SLM_HF_SECRET_NAME")
    for name in planted:
        monkeypatch.setenv(name, "made-up-canary-value")
    spy, _seen = _popen_with_program([sys.executable, "-I", "-c", _leaky_child_program()])
    monkeypatch.setattr(sr.subprocess, "Popen", spy)
    snippet = ("def reward(response, ground_truth):\n"
               "    return 1.0 if response in os.environ else 0.0\n")
    pairs = [(name, "") for name in planted] + [("SLM_SANDBOX_CHILD", "")]
    out = sr.run_snippet(snippet, pairs, timeout=30)
    assert out.load_error is None and not out.timed_out
    assert [r["score"] for r in out.results] == [0.0] * len(planted) + [1.0]


@pytest.mark.skipif(not LINUX, reason="prctl(PR_SET_DUMPABLE) is Linux")
def test_the_parent_is_non_dumpable_before_the_child_is_spawned(monkeypatch):
    """The property the environment allowlist silently depends on: the CHILD's env
    carries no credentials, but the PARENT's still does, and a same-uid child may
    read a dumpable parent's /proc/<pid>/environ. So the flag must be clear by the
    time Popen runs — asserted at the spawn itself, from inside the Popen call —
    and the child must be its own session, so the group kill below has a group."""
    sr._prctl(sr._PR_SET_DUMPABLE, 1)  # the default every process starts with
    assert sr._prctl(sr._PR_GET_DUMPABLE) == 1
    spy, seen = _popen_with_program(None)
    monkeypatch.setattr(sr.subprocess, "Popen", spy)
    out = sr.run_snippet(GOOD, [("a", "a")], timeout=20)
    assert out.results == [{"score": 1.0}]
    assert seen["dumpable_at_spawn"] == 0
    assert seen["kw"]["start_new_session"] is True
    assert sr._prctl(sr._PR_GET_DUMPABLE) == 0


@pytest.mark.skipif(not LINUX, reason="/proc/<pid>/environ is Linux")
@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any process's environ, whatever its dumpable flag")
def test_a_same_uid_child_cannot_read_the_parents_environment(monkeypatch):
    """The read itself, end to end. The probe stands in for an escaped snippet: a
    `-I` child spawned with the sandbox's exact Popen arguments that opens
    /proc/<ppid>/environ. Positive control first — with the parent dumpable the
    read SUCCEEDS — then through run_snippet, where it must be refused. The probe
    reports success/refusal through its exit code, never the content."""
    sr._prctl(sr._PR_SET_DUMPABLE, 1)
    control = subprocess.run([sys.executable, "-I", "-c", _PROBE_READS_PARENT_ENVIRON],
                             env=sr._child_env(), timeout=30)
    if control.returncode != 0:  # pragma: no cover — hardened /proc (hidepid) hosts
        pytest.skip("this host hides /proc/<pid>/environ from a same-uid child already")
    spy, seen = _popen_with_program([sys.executable, "-I", "-c", _PROBE_READS_PARENT_ENVIRON])
    monkeypatch.setattr(sr.subprocess, "Popen", spy)
    sr.run_snippet(GOOD, [("a", "a")], timeout=20)
    assert seen["proc"].returncode == 13, "the child read the parent's environment"


def test_the_sandbox_fails_closed_when_the_parent_cannot_hide_itself(monkeypatch):
    """A boundary with a known hole is not one: if this process cannot make itself
    non-dumpable, nothing is spawned and the caller gets a platform-fault sentence
    in plain words, not a snippet that ran beside readable credentials."""
    monkeypatch.setattr(sr, "_hide_parent_from_child", lambda: False)
    spawned = []
    monkeypatch.setattr(sr.subprocess, "Popen", lambda *a, **kw: spawned.append(1))
    out = sr.run_snippet(GOOD, [("a", "a")], timeout=10)
    assert out.load_error and "could not start" in out.load_error
    assert "hide its own memory" in out.load_error and "not a fault of the snippet" in out.load_error
    assert not spawned and not out.results and not out.timed_out


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork() on this platform")
@pytest.mark.skipif(os.geteuid() == 0, reason="RLIMIT_NPROC is not enforced for root")
def test_the_child_cannot_fork_once_its_limits_apply():
    """The child's own half: after `_apply_limits` — the real one, loaded from the
    module by path exactly as the child loads scoring.py — fork() fails with EAGAIN.
    No grandchild can be created in the first place, limits or not on the parent."""
    probe = textwrap.dedent(f"""
        import importlib.util, os, sys
        spec = importlib.util.spec_from_file_location("sandbox_runner", {str(sr._THIS_FILE)!r})
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod._apply_limits(0, 0)   # what the child does right before the snippet runs
        try:
            pid = os.fork()
        except BlockingIOError:   # EAGAIN: the fork guard
            sys.exit(13)
        if pid == 0:
            os._exit(0)
        os.waitpid(pid, 0)
        sys.exit(0)
    """)
    r = subprocess.run([sys.executable, "-I", "-c", probe], env=sr._child_env(),
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == 13, r.stderr


@pytest.mark.skipif(not LINUX or not hasattr(os, "fork"), reason="process groups + /proc are read on Linux")
def test_an_escaped_snippet_leaves_no_process_behind_after_a_normal_return(tmp_path, monkeypatch):
    """Guards defeated, fork guard off (the leaky child program): reward() forks a
    5-minute sleeper that drops its pipes, then returns normally. The child exits,
    the batch scores — and the grandchild must be dead when run_snippet returns,
    because the parent kills the whole process group after a normal return too.
    A plain proc.kill() would leave exactly this process running."""
    pidfile = tmp_path / "grandchild.pid"
    spy, seen = _popen_with_program([sys.executable, "-I", "-c", _leaky_child_program()])
    monkeypatch.setattr(sr.subprocess, "Popen", spy)
    out = sr.run_snippet(_forking_snippet(pidfile, "return 1.0"), [("a", "a")], timeout=30)
    gc = _wait_for_pid(pidfile)
    try:
        assert out.load_error is None and out.results == [{"score": 1.0}]
        assert seen["kw"]["start_new_session"] is True
        assert _dead(gc), "the fork()ed grandchild outlived run_snippet"
    finally:
        _reap(gc)


@pytest.mark.skipif(not LINUX or not hasattr(os, "fork"), reason="process groups + /proc are read on Linux")
def test_a_grandchild_dies_with_a_hung_child_at_the_deadline(tmp_path, monkeypatch):
    """The deadline path: the snippet forks the sleeper and then hangs. The parent
    kills the GROUP at the deadline — child and grandchild — not just the pid it
    spawned, so a process the snippet started cannot sit in a Lambda's frozen
    execution environment waiting for the next caller's event."""
    pidfile = tmp_path / "grandchild.pid"
    spy, _seen = _popen_with_program([sys.executable, "-I", "-c", _leaky_child_program()])
    monkeypatch.setattr(sr.subprocess, "Popen", spy)
    out = sr.run_snippet(_forking_snippet(pidfile, "while True: pass"), [("a", "a")], timeout=2)
    gc = _wait_for_pid(pidfile)
    try:
        assert out.timed_out and not out.results
        assert _dead(gc), "the fork()ed grandchild outlived the deadline kill"
    finally:
        _reap(gc)


# --- the child can open nothing once the snippet runs ----------------------------

def test_the_child_can_open_nothing_once_its_limits_apply():
    """The child's own half of the descriptor limit, as the child applies it: the
    real `_preload_modules` and `_apply_limits`, loaded from the module by path.
    After them a file, a directory listing, a socket and a pipe are each refused
    with EMFILE and a dup() is refused too, an import of a module that a snippet
    may use reads no file, and the descriptor the child was started with still
    carries the result."""
    pytest.importorskip("resource")
    probe = textwrap.dedent(f"""
        import errno, importlib.util, os, socket, sys
        spec = importlib.util.spec_from_file_location("sandbox_runner", {str(sr._THIS_FILE)!r})
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod._preload_modules()
        mod._apply_limits(0, 0)   # what the child does right before the snippet runs
        refused = 0
        for attempt in (lambda: open({str(sr._THIS_FILE)!r}),
                        lambda: os.listdir("/"),
                        lambda: socket.socket(),
                        lambda: os.pipe()):
            try:
                attempt()
            except OSError as e:
                refused += e.errno == errno.EMFILE
        try:
            os.dup(1)
        except OSError:
            refused += 1
        import collections, heapq, json, math, re, string   # loaded before: no file is read
        os.write(1, b"ok")
        sys.exit(13 if refused == 5 else 0)
    """)
    r = subprocess.run([sys.executable, "-I", "-c", probe], env=sr._child_env(),
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == 13, r.stderr
    assert r.stdout == "ok"


def test_an_escaped_snippet_opens_no_file_and_no_socket(monkeypatch):
    """End to end, guards defeated and the limits ON (the leaky child program):
    reward() holds the real `os` and `socket` and tries each door. 1.0 = the kernel
    refused it for want of a descriptor (errno 24, EMFILE). The last row is the
    control and the limit's own edge, said plainly: a stat needs no descriptor, so
    it goes through — as would a delete or a rename by path."""
    pytest.importorskip("resource")
    spy, _seen = _popen_with_program(
        [sys.executable, "-I", "-c", _leaky_child_program(limits=True)])
    monkeypatch.setattr(sr.subprocess, "Popen", spy)
    snippet = ("def reward(response, ground_truth):\n"
               "    try:\n"
               "        if response == 'file':\n"
               "            os.open(ground_truth, os.O_RDONLY)\n"
               "        elif response == 'listing':\n"
               "            os.listdir('/')\n"
               "        elif response == 'socket':\n"
               "            socket.socket()\n"
               "        elif response == 'pipe':\n"
               "            os.pipe()\n"
               "        elif response == 'stat':\n"
               "            os.stat(ground_truth)\n"
               "    except Exception as e:\n"
               "        return 1.0 if e.errno == 24 else 0.5\n"
               "    return 0.0\n")
    here = str(sr._THIS_FILE)
    pairs = [("file", here), ("listing", ""), ("socket", ""), ("pipe", ""), ("stat", here)]
    out = sr.run_snippet(snippet, pairs, timeout=30)
    assert out.load_error is None and not out.timed_out
    assert [r["score"] for r in out.results] == [1.0, 1.0, 1.0, 1.0, 0.0]


def test_honest_snippets_need_no_new_descriptor():
    """The descriptor limit must not cost the honest case: every module a snippet
    may import, imported at the top and again inside reward(); a compiled pattern;
    the standard library's own lazy imports behind Counter.most_common and a named
    escape in a pattern; a print; and a raise that still reads as the author's."""
    snippet = (
        "import collections, json, math, re, string\n"
        "import scoring\n"
        "from collections import Counter\n"
        "PAT = re.compile(r'[a-z]+')\n"
        "def reward(response, ground_truth):\n"
        "    import json as j2\n"
        "    words = PAT.findall(response.lower())\n"
        "    top = Counter(words).most_common(2)\n"
        "    dash = re.sub(r'\\N{EM DASH}', '-', response, 1)\n"
        "    print('scoring', len(words))\n"
        "    if response == 'boom':\n"
        "        raise ValueError('kaboom')\n"
        "    ok = j2.loads(json.dumps({'n': len(top)}))['n'] >= 1 and math.sqrt(4) == 2.0\n"
        "    f1 = scoring.score('token_f1', response, ground_truth)\n"
        "    return 1.0 if ok and string.capwords(dash) and f1 >= 0 else 0.0\n")
    validate_snippet(snippet)
    assert try_reward(snippet, "alpha beta alpha", "alpha") == 1.0
    with pytest.raises(RewardError) as e:
        try_reward(snippet, "boom", "alpha")
    assert "kaboom" in str(e.value)


def test_the_group_kill_tolerates_an_already_empty_group():
    """After a normal return the group is usually empty; killpg answers ESRCH and
    that is the expected case, never an error the caller sees."""
    class _Gone:
        pid = 2 ** 22 - 7  # above pid_max on every default kernel: nothing to kill

    sr._kill_group(_Gone())  # must not raise
