# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Out-of-process execution of user-authored reward snippets.

WHY A CHILD PROCESS: a reward snippet is code that its author controls, and the
backend process that serves the snippet dry run — `reward_functions.try_reward`,
behind POST /api/reward-functions/try — holds the platform's own IAM
credentials. An AST allowlist (`reward_functions.validate_snippet`), a
restricted-`__builtins__` mapping and read-only module façades are not a
security boundary and cannot be made one. CPython hands a pure-Python frame
several routes back to the real interpreter that an AST pass cannot see and a
curated `__builtins__` does not guard:

  * NON-dunder introspection attributes (`gi_frame`, `f_back`, `f_builtins`,
    `tb_frame`, …) walk from an ordinary generator or traceback to the CALLER's
    frame, whose builtins are the real ones;
  * a string carries the dunder the AST was looking for — through `str.format`
    field access or through a subscript — so the dangerous name never appears as
    a name at all, and a string put together at run time is seen by no parser;
  * a façade hands out the REAL functions of a module, and a real function
    still carries references to its module's own state, from which the
    interpreter's modules and the process environment can be reached.

Code that found such a route inside the backend process would run with those
credentials, and from there could read or write every other tenant's S3 state.
Restricted builtins are a *typo guard*, not a jail.

THE BOUNDARY: untrusted snippets do not run in the backend process.
`run_snippet` spawns a short-lived child interpreter that has

  * no AWS credentials — the child's environment is built by ALLOWLIST, so
    nothing credential-bearing can be inherited by accident, plus IMDS is
    disabled and the shared credentials/config files point at os.devnull;
  * no importable platform code — the child runs in isolated mode (`-I`) and
    loads the one module it needs (`reward_templates/scoring.py`, stdlib-only) by
    absolute path, so the `app` package (and with it boto3, the store, the
    tenancy context) is never imported;
  * a CPU-time and address-space rlimit, and a hard wall-clock deadline enforced
    by the parent, which kills the child;
  * a parent that has hidden its own memory and environment first — the parent
    makes itself non-dumpable (prctl PR_SET_DUMPABLE = 0) before every spawn, so
    the child, which runs as the SAME uid, cannot open /proc/<ppid>/environ (the
    Lambda handler's initial environment block, AWS_* credentials included), nor
    its maps, mem or fd table: on Linux the dumpable flag, not the uid, is what
    gates those files (a same-uid child reads a dumpable parent's environment one
    open() away);
  * nothing that outlives the run — the child is its own session and process
    group and the parent SIGKILLs the whole group, at the deadline and after a
    normal return alike (a plain kill() of the child would leave a fork()ed
    grandchild running); the child also caps RLIMIT_NPROC at 0 after its one
    module load, so fork(), threads and subprocesses fail with EAGAIN inside it;
  * no new file descriptor once the snippet runs — after it has loaded every
    module a snippet may import, the child lowers RLIMIT_NOFILE to 0, so no file,
    no directory listing, no socket and no pipe can be opened by whatever code
    runs in it; the result leaves through the descriptor the child was started
    with.

Even a complete escape inside the child then finds no credentials, no way back
into the parent, no file or socket to open, and no long-lived process to wedge.
THE LIMITS, SAID PLAINLY: the child is a process inside the backend's own
execution environment, not a separate function, and it runs as the same uid. The
descriptor limit does not end what needs no descriptor: an escaped child can
still stat, delete, rename or truncate BY PATH a file that this uid owns — the
files that the backend left under its scratch directory (SLM_SCRATCH_DIR) in a
warm execution environment among them — and can signal a process of this uid.
It cannot read such a file's content, and it cannot list a directory.
`validate_snippet` and the restricted builtins stay as DEFENCE-IN-DEPTH and for an
actionable editor error — never as the boundary.

The same child scores a whole batch of (response, ground_truth) pairs in ONE
spawn, so the reward Lambda's handler (one batch of rollouts per invocation) pays
for one process, not one per row.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

_THIS_FILE = Path(__file__).resolve()
_APP_DIR = _THIS_FILE.parent
# The eval.py mirror a snippet scores with. Loaded by absolute path in the child
# (it is stdlib-only, exactly as the reward Lambda's flat packaging requires), so
# the child never imports the `app` package.
_SCORING_PATH = _APP_DIR / "reward_templates" / "scoring.py"
if not _SCORING_PATH.exists():
    # Flat packaging: the RLVR reward Lambda zip ships this file beside
    # scoring.py and the snippet (reward_functions.build_lambda_zip).
    _SCORING_PATH = _APP_DIR / "scoring.py"

# Modules a snippet may import, and WHICH NAMES of each it may touch. `scoring` is
# our eval.py mirror; the rest are safe stdlib for parsing/measuring answers.
#
# The per-module name list is load-bearing, not documentation. A live module object
# carries private references straight back into the interpreter — `collections._sys`
# IS the `sys` module, so `collections._sys.modules["os"]` was a complete escape from
# an allowlist of nothing but "harmless" stdlib. `_safe_import`
# and the direct `scoring` bind therefore hand the snippet a _SafeModule FAÇADE built
# from these names, never the real module, so there is no private edge to walk — and
# the from-import validator (validate_snippet) refuses any name not listed here.
MODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    "scoring": ("score", "extract_answer", "METRIC_NAMES"),
    "json": ("loads", "dumps", "JSONDecodeError"),
    "re": ("compile", "escape", "findall", "finditer", "fullmatch", "match",
           "search", "split", "sub", "subn",
           "DOTALL", "IGNORECASE", "MULTILINE", "VERBOSE", "I", "M", "S", "X"),
    "math": ("ceil", "copysign", "e", "exp", "fabs", "floor", "fsum", "inf",
             "isclose", "isfinite", "isinf", "isnan", "log", "log2", "log10",
             "nan", "pi", "sqrt", "tau", "trunc"),
    "string": ("ascii_letters", "ascii_lowercase", "ascii_uppercase", "capwords",
               "digits", "hexdigits", "octdigits", "printable", "punctuation",
               "whitespace"),
    # namedtuple is deliberately absent: it builds a class via exec internally and
    # a reward function has no need for it.
    "collections": ("Counter", "OrderedDict", "defaultdict", "deque"),
}
ALLOWED_IMPORTS = frozenset(MODULE_EXPORTS)

# Builtins a pure scoring function legitimately needs. Everything capable of
# reaching the filesystem/network/interpreter — eval/exec/compile/open/input/
# __import__/globals/locals/vars/getattr/setattr/type/object/super/… — is
# DELIBERATELY omitted. This is a typo guard and an ergonomics feature, NOT the
# boundary: see the module docstring for why a curated mapping cannot be one.
SAFE_BUILTIN_NAMES = frozenset({
    "abs", "all", "any", "ascii", "bin", "bool", "bytearray", "bytes", "chr",
    "complex", "dict", "divmod", "enumerate", "filter", "float", "format",
    "frozenset", "hex", "int", "isinstance", "issubclass", "iter", "len", "list",
    "map", "max", "min", "next", "oct", "ord", "pow", "print", "range", "repr",
    "reversed", "round", "set", "slice", "sorted", "str", "sum", "tuple", "zip",
    # exception types a reward may raise/catch
    "Exception", "ValueError", "TypeError", "KeyError", "IndexError",
    "ZeroDivisionError", "ArithmeticError", "AttributeError", "StopIteration",
    "RuntimeError",
})


class _SafeModule:
    """A read-only façade exposing only the allowlisted names of one module.

    The sandbox hands these out instead of real module objects, and the distinction
    is the whole point: a live module is a doorway back into
    the interpreter, because modules keep private aliases to their own imports.
    `collections._sys` is the real `sys` module, so a snippet that got hold of the
    genuine `collections` could reach `sys.modules["os"]` and run anything — under an
    import allowlist that looked entirely harmless. A façade has no such edge.

    `__getattribute__` (not `__getattr__`) is overridden so EVERY lookup goes through
    the allowlist, including dunders — there is no `__class__`/`__dict__` to pivot off
    even if a snippet somehow defeats validate_snippet.
    """

    __slots__ = ("_name", "_exports")

    def __init__(self, name: str, exports: dict[str, Any]) -> None:
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_exports", exports)

    def __getattribute__(self, item: str) -> Any:
        exports = object.__getattribute__(self, "_exports")
        if item in exports:
            return exports[item]
        modname = object.__getattribute__(self, "_name")
        raise AttributeError(
            f"{modname}.{item} is not available to a reward snippet "
            f"(allowed: {', '.join(sorted(exports))})"
        )

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("modules are read-only inside a reward snippet")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("modules are read-only inside a reward snippet")


def _scoring_facade(scoring_mod: Any) -> _SafeModule:
    """The `scoring` façade, built from whichever scoring module the caller loaded
    (the in-process mirror in the parent, the by-path load in the child)."""
    names = MODULE_EXPORTS["scoring"]
    return _SafeModule("scoring", {n: getattr(scoring_mod, n)
                                   for n in names if hasattr(scoring_mod, n)})


def _stdlib_facade(root: str) -> _SafeModule:
    """The façade for an allowlisted STDLIB module (never `scoring`)."""
    import importlib

    source = importlib.import_module(root)
    names = MODULE_EXPORTS[root]
    return _SafeModule(root, {n: getattr(source, n) for n in names if hasattr(source, n)})


def sandbox_globals(scoring_mod: Any) -> dict[str, Any]:
    """Fresh exec-globals whose `__builtins__` is the curated safe subset and whose
    `__import__` resolves only ALLOWED_IMPORTS — each to a read-only `_SafeModule`
    façade, so `import collections` cannot become `collections._sys.modules["os"]`.
    `scoring` resolves to a façade over the module passed in (no sys.modules touch).

    Two layers of defence, both real: the AST allowlist (validate_snippet) is the
    author-time error message, this façade+builtins pair is what makes an escaped
    snippet find no interpreter edges, and — the actual boundary — the child process
    has no credentials and no `app` package.
    """
    import builtins as _b

    # One façade per module for the life of this namespace (immutable, no mutation).
    cache: dict[str, _SafeModule] = {"scoring": _scoring_facade(scoring_mod)}

    def _safe_import(name: str, globals=None, locals=None,  # noqa: A002
                     fromlist=(), level=0):
        """The sandbox's `__import__`: only allowlisted TOP-LEVEL modules resolve, to
        a _SafeModule façade rather than the real module. Submodule paths
        (`collections.abc`, `json.decoder`) are refused outright — every allowlisted
        module is a single top-level name."""
        root = name.split(".")[0]
        if root != name:
            raise ImportError(
                f"import of the submodule {name!r} is not allowed in a reward snippet"
            )
        if root not in ALLOWED_IMPORTS:
            raise ImportError(f"import of {name!r} is not allowed in a reward snippet")
        proxy = cache.get(root)
        if proxy is None:
            proxy = _stdlib_facade(root)
            cache[root] = proxy
        return proxy

    safe = {n: getattr(_b, n) for n in SAFE_BUILTIN_NAMES if hasattr(_b, n)}
    safe["__import__"] = _safe_import
    # Bind the `scoring` façade directly too, so a snippet that scores with
    # `scoring.score(...)` need not `import scoring` — matching the deployed handler
    # where scoring.py is packaged flat. The façade, not the real module.
    return {"__builtins__": safe, "scoring": cache["scoring"]}


# --------------------------------------------------------------------------- #
# Parent side: spawn, feed, read back.
# --------------------------------------------------------------------------- #

# Environment variables the child DOES inherit. An allowlist rather than a
# blocklist on purpose: a blocklist has to be updated every time a new secret-
# bearing variable is introduced anywhere in the deployment, and the day it is
# not is the day the sandbox leaks one.
_ENV_PASSTHROUGH = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "TZ")


def _child_env() -> dict[str, str]:
    """A minimal, credential-free environment for the sandbox child."""
    env = {k: os.environ[k] for k in _ENV_PASSTHROUGH if k in os.environ}
    env.update({
        # No ~/.aws to read, no IMDS to ask, and both SDK config files empty. The
        # child has no AWS_* variables at all (the allowlist above drops them), so
        # these are the belt to that braces on a non-Lambda host.
        "HOME": "/nonexistent",
        "AWS_EC2_METADATA_DISABLED": "true",
        "AWS_SHARED_CREDENTIALS_FILE": os.devnull,
        "AWS_CONFIG_FILE": os.devnull,
        # Lets the child assert it is the child (and lets a test prove the
        # snippet really ran out of process).
        "SLM_SANDBOX_CHILD": "1",
    })
    return env


def _mem_cap_mb() -> int:
    """Address-space cap for the child, in MiB.

    Under Lambda, half the function's configured memory: the child must die on its
    own limit BEFORE it can push the whole function into an OOM kill, which would
    take the parent's request down with it and read as a platform fault rather
    than a snippet fault. 1 GiB elsewhere. `SLM_SANDBOX_MEM_MB` overrides; 0
    disables the cap.
    """
    override = os.environ.get("SLM_SANDBOX_MEM_MB", "").strip()
    if override:
        try:
            return max(0, int(override))
        except ValueError:
            pass
    fn_mem = os.environ.get("AWS_LAMBDA_FUNCTION_MEMORY_SIZE", "").strip()
    if fn_mem:
        try:
            return max(256, int(fn_mem) // 2)
        except ValueError:
            pass
    return 1024


# linux/prctl.h. The dumpable flag decides whether OTHER processes of the same uid
# may read this process's memory-backed /proc files (environ, maps, mem, the fd
# table): the kernel's ptrace_may_access() checks it, not just the uid.
_PR_SET_DUMPABLE = 4
_PR_GET_DUMPABLE = 3


def _prctl(option: int, arg: int = 0) -> int | None:
    """Linux prctl(2) through libc. None where there is no prctl to call (not
    Linux, or no ctypes); otherwise the call's own result — 0 on success for a
    PR_SET_*, the flag's value for PR_GET_DUMPABLE, -1 on failure."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        import ctypes

        fn = ctypes.CDLL(None, use_errno=True).prctl
        fn.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong,
                       ctypes.c_ulong]
        fn.restype = ctypes.c_int
        return int(fn(option, arg, 0, 0, 0))
    except (OSError, AttributeError, ValueError, TypeError):  # no libc symbol, no ctypes
        return None


def _hide_parent_from_child() -> bool:
    """Make THIS process non-dumpable before the child exists. True when it is.

    The child runs as the same uid as this process, and the allowlisted environment
    it is handed (`_child_env`) drops every AWS_* variable from the CHILD — but the
    PARENT's initial environment block still holds them (under Lambda:
    AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY / AWS_SESSION_TOKEN and the runtime
    API address), and a same-uid process may read /proc/<pid>/environ, maps, mem
    and the fd table of any DUMPABLE process of that uid. The test suite
    reproduces it: a `-I` child with the sandbox's own environment reads a
    dumpable parent's initial environment, and gets EACCES once the parent has
    cleared PR_SET_DUMPABLE. Non-dumpable, those files are root-owned and mode
    0400, so the open() fails before any content is read.

    Scope of the flag: per process. A fork()ed child inherits it; an execve() of an
    ordinary binary resets it to 1 in the NEW image only — so the sandbox child is
    itself dumpable, which is fine, it holds nothing. Side effects on this process:
    no core dumps, same-uid debuggers need root to attach, and it can no longer
    open its OWN /proc/self/environ (os.environ is unaffected; status, statm, maps,
    the fd table, exe and cwd stay readable to it) — nothing in this platform reads
    /proc/*/environ. Called before EVERY spawn rather than once: it costs a few
    microseconds and holds even if something re-enabled dumping in between.

    Not Linux: there is no /proc of this shape to protect and no prctl — True, so
    the spawn proceeds (the macOS dev box). Linux and the call fails: False, and
    run_snippet refuses to spawn — the credential-free child is the boundary, and a
    boundary with a known hole is not one.
    """
    if not sys.platform.startswith("linux"):
        return True
    return _prctl(_PR_SET_DUMPABLE, 0) == 0


def _kill_group(proc: "subprocess.Popen[bytes]") -> None:
    """SIGKILL the child's whole process group — the child and anything it managed to
    fork — never only the direct child.

    `start_new_session=True` made the child the leader of a fresh session and
    process group, so the group id is the child's pid. Killing that pid alone (a
    plain `proc.kill()`) would leave a fork()ed grandchild running; inside Lambda
    such a process persists in the frozen execution environment and could race
    the runtime API for the NEXT caller's event. Called at the deadline
    AND after a normal return — a grandchild that closed its inherited pipes
    outlives a child that returned normally, and the fork guard in the child
    (`_apply_limits`) is not enforced for root.

    Safe after the child was reaped: Linux keeps a pid number reserved while any
    member of its process group lives, so the id cannot have been handed to a
    stranger while there is anything left to kill; with nothing left, killpg
    answers ESRCH — the expected case, swallowed.
    """
    try:
        if hasattr(os, "killpg"):
            os.killpg(proc.pid, signal.SIGKILL)
        else:  # pragma: no cover — no process groups on this platform
            proc.kill()
    except OSError:  # ESRCH: the group is already empty
        pass


class SandboxResult:
    """Outcome of one sandbox run.

    * timed_out — the child was killed at the wall-clock deadline.
    * load_error — the snippet failed to compile/exec, defined no callable
      `reward()`, or the sandbox itself could not run. A fault of the whole
      snippet (or of the platform), never of one sample.
    * results — per pair, in input order: {"score": float} or {"error": str}.
    """

    __slots__ = ("timed_out", "load_error", "results")

    def __init__(self, *, timed_out: bool = False, load_error: str | None = None,
                 results: list[dict[str, Any]] | None = None):
        self.timed_out = timed_out
        self.load_error = load_error
        self.results = results or []


def run_snippet(snippet: str, pairs: list[tuple[str, str]], *,
                timeout: float) -> SandboxResult:
    """Exec `snippet` and score each (response, ground_truth) pair in a short-lived,
    credential-free child interpreter. `pairs` may be empty — a load-only check.

    `timeout` is a wall-clock cap in seconds; <= 0 disables it, matching the
    contract of the limit knob in snippet_guard. On timeout the child is
    killed and `timed_out` is True. A crash, or output we cannot parse, surfaces as
    `load_error` so the caller returns an actionable message instead of a 500.
    """
    if not sys.executable:  # pragma: no cover — no interpreter to spawn
        return SandboxResult(load_error="reward sandbox unavailable: no Python "
                                        "interpreter to run the snippet in")
    cpu_seconds = int(timeout) if timeout and timeout > 0 else 0
    req = json.dumps({
        "snippet": snippet,
        "pairs": [[p[0], p[1]] for p in pairs],
        "cpuSeconds": cpu_seconds,
        "memMb": _mem_cap_mb(),
    })
    # BEFORE the child exists: hide this process's memory and environment from it
    # (see _hide_parent_from_child). Fail CLOSED when that cannot be done — the
    # credential-free child is the boundary, and this is part of what makes it one.
    if not _hide_parent_from_child():
        return SandboxResult(load_error="reward sandbox could not start: this process "
                                        "could not hide its own memory and environment "
                                        "from the snippet's child (prctl PR_SET_DUMPABLE "
                                        "failed), so the snippet was not run — a platform "
                                        "fault, not a fault of the snippet")
    try:
        proc = subprocess.Popen(
            # -I: isolated mode. Ignores PYTHONPATH/PYTHONHOME, skips user site,
            # and (3.11+) does not prepend the script's directory to sys.path — so
            # the snippet cannot import this platform's own modules by name. The
            # child needs no sys.path at all: it loads scoring.py by absolute path.
            [sys.executable, "-I", str(_THIS_FILE)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env=_child_env(), cwd=str(_APP_DIR), close_fds=True,
            # Its own session and process group, so the parent can kill EVERYTHING
            # the snippet started, not just the interpreter it spawned (_kill_group).
            # setsid() happens in the C fork/exec path, which is safe with threads
            # (unlike preexec_fn — see _apply_limits for why that is not used).
            start_new_session=True,
        )
    except (OSError, ValueError) as e:
        # Could not even spawn. Fail CLOSED — never fall back to in-process exec,
        # which this module exists to prevent.
        return SandboxResult(load_error=f"reward sandbox could not start: {e}")

    try:
        out, _err = proc.communicate(req.encode("utf-8"),
                                    timeout=timeout if timeout and timeout > 0 else None)
    except subprocess.TimeoutExpired:
        _kill_group(proc)
        try:
            proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:  # pragma: no cover — kill should suffice
            pass
        return SandboxResult(timed_out=True)
    # The child has exited and been reaped; anything it forked has not. Sweep the
    # group so no process of this run outlives this call (see _kill_group).
    _kill_group(proc)

    text = (out or b"").decode("utf-8", "replace").strip()
    if not text:
        return SandboxResult(load_error="the reward sandbox produced no output — the "
                                        "snippet may have exhausted its memory limit "
                                        "or crashed the interpreter")
    # The child writes exactly one JSON object to fd 1 and sends the snippet's own
    # prints to stderr, so the last line is authoritative even if something did
    # slip through.
    try:
        payload = json.loads(text.splitlines()[-1])
    except (json.JSONDecodeError, ValueError, IndexError):
        return SandboxResult(load_error="the reward sandbox returned an unreadable result")
    if not isinstance(payload, dict):
        return SandboxResult(load_error="the reward sandbox returned an unreadable result")

    if not payload.get("ok"):
        return SandboxResult(load_error=str(payload.get("error")
                                            or "the snippet failed to load"))
    results = payload.get("results")
    return SandboxResult(results=list(results) if isinstance(results, list) else [])


# --------------------------------------------------------------------------- #
# Child side: `python -I sandbox_runner.py`. Reads one request on stdin, writes
# one result object to fd 1. Runs with no AWS credentials and no `app` package.
# --------------------------------------------------------------------------- #

def _emit(payload: dict[str, Any]) -> None:  # pragma: no cover — child process only
    """Write the result to fd 1 directly. Deliberately NOT through sys.stdout: the
    snippet's own prints are pointed at stderr by replacing that object, and going
    to the descriptor means no amount of snippet-side fiddling with sys.stdout can
    corrupt or suppress the result the parent parses."""
    os.write(1, json.dumps(payload).encode("utf-8"))


def _exc_text(exc: BaseException) -> str:  # pragma: no cover — child process only
    """Describe an exception in a way that is never blank.

    `str(MemoryError())` is the empty string, and a memory bomb is exactly the
    snippet fault a user is most likely to hit here — reporting it as "failed to
    load: " with nothing after the colon tells them nothing. So name the class
    whenever the message is empty.
    """
    msg = str(exc).strip()
    return f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__


def _apply_limits(cpu_seconds: int, mem_mb: int) -> None:  # pragma: no cover — child only
    """Cap the child's own CPU time and address space.

    Applied by the child to ITSELF rather than through `subprocess(preexec_fn=...)`
    for two reasons, both load-bearing here:

      * `preexec_fn` runs between fork and exec in a process that has threads —
        this backend serves sync handlers on an AnyIO worker pool and runs the
        reconcile writer loop — and only async-signal-safe calls are legal there.
        CPython documents it as unsafe with threads; a deadlocked child would hang
        the request instead of scoring it.
      * an address-space limit imposed BEFORE exec applies to interpreter startup,
        where it can stop CPython from starting at all. Applied here it lands after
        startup and after the one module load, so it bounds the SNIPPET.
    """
    try:
        import resource
    except ImportError:  # not POSIX — the parent's wall-clock kill still applies
        return
    if cpu_seconds > 0:
        try:
            # Soft limit raises SIGXCPU, hard limit one second later is SIGKILL:
            # covers CPU burnt inside a single C call, which a wall-clock
            # interrupt in the parent's own thread could never reach.
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds + 1, cpu_seconds + 2))
        except (ValueError, OSError):
            pass
    if mem_mb > 0:
        try:
            soft = mem_mb * 1024 * 1024
            _, hard = resource.getrlimit(resource.RLIMIT_AS)
            if hard != resource.RLIM_INFINITY:
                soft = min(soft, hard)
            resource.setrlimit(resource.RLIMIT_AS, (soft, hard))
        except (ValueError, OSError):
            pass
    # No fork(), no thread, no subprocess from here on. RLIMIT_NPROC bounds how
    # many processes this uid may have before a clone() by THIS process fails; 0
    # makes every clone() fail with EAGAIN (rlimits are per process — the parent's
    # own limit is untouched). The snippet runs after this line and needs none of
    # them; the result leaves through os.write. Not enforced for root
    # (CAP_SYS_RESOURCE) — Lambda's handler is not root — and the parent's group
    # kill (_kill_group) covers whatever this does not.
    try:
        resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))
    except (ValueError, OSError, AttributeError):
        pass
    # No new descriptor from here on, whatever code runs: no file, no directory
    # listing, no socket, no pipe. RLIMIT_NOFILE is one more than the highest
    # number a NEW descriptor may take, so 0 makes every open(), socket(), pipe()
    # and dup() fail with EMFILE; the soft and the hard limit are both lowered, so
    # this process cannot raise it again. The descriptors the child was started
    # with stay usable — the result leaves through fd 1. `_preload_modules` has to
    # run first: an import that still had to read a file would fail here too. This
    # does NOT end what needs no descriptor — a stat, an unlink, a rename or a
    # truncate by path, a signal to another process of this uid.
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (0, 0))
    except (ValueError, OSError, AttributeError):
        pass


# What the child imports BEFORE it gives up opening files (`_apply_limits`): every
# module a snippet may import, and the modules that their exported functions
# import lazily — Counter.most_common (heapq), a \N{...} escape in a pattern
# (unicodedata) and a deprecation notice raised inside re (warnings). A snippet's
# own `import` then finds each module loaded and reads no file.
_PRELOAD_MODULES = tuple(sorted(ALLOWED_IMPORTS - {"scoring"})) + (
    "heapq", "unicodedata", "warnings")


def _preload_modules() -> None:  # pragma: no cover — child process only
    import importlib

    for name in _PRELOAD_MODULES:
        try:
            importlib.import_module(name)
        except ImportError:  # absent from this build of Python; the snippet's own import says so
            pass


def _load_scoring() -> Any:  # pragma: no cover — child process only
    """Load reward_templates/scoring.py by absolute path.

    By path, not by import, so the child never executes `app/__init__.py` — which
    imports boto3 to install the solution user-agent. Keeping boto3 out of the
    sandbox child costs the escape its most useful library and the dry-run a few
    hundred milliseconds of import time.
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location("scoring", str(_SCORING_PATH))
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load the scoring mirror from {_SCORING_PATH}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["scoring"] = mod
    spec.loader.exec_module(mod)
    return mod


def _run_child() -> None:  # pragma: no cover — exercised via subprocess in tests
    try:
        req = json.loads(sys.stdin.read())
    except (json.JSONDecodeError, ValueError):
        _emit({"ok": False, "error": "bad sandbox request"})
        return
    snippet = req.get("snippet") or ""
    pairs = req.get("pairs") or []

    try:
        scoring_mod = _load_scoring()
    except Exception as e:  # noqa: BLE001 — a platform fault, reported not raised
        _emit({"ok": False, "error": f"reward sandbox could not initialise: {e}"})
        return

    # sandbox_globals already binds `scoring` to a read-only façade AND routes
    # `import scoring`/`import re`/… through façade-returning __import__. Do NOT
    # rebind the real module here — `scoring_mod` is a live module object, and
    # `scoring._sys`/`scoring.re.…` would be an edge straight back into the
    # interpreter. The façade is the whole point.
    ns = sandbox_globals(scoring_mod)

    # From here on the snippet's stdout must not reach fd 1 (see _emit) — a
    # print() in a reward function is a debugging habit, not a protocol violation.
    sys.stdout = sys.stderr
    # Every module a snippet may import is loaded now, because the limits below
    # end the child's ability to open a file.
    _preload_modules()
    _apply_limits(int(req.get("cpuSeconds") or 0), int(req.get("memMb") or 0))

    try:
        exec(compile(snippet, "<reward-snippet>", "exec"), ns)  # noqa: S102  # nosec B102 - the child IS the sandbox: a short-lived interpreter with an allow-listed environment, no AWS credentials, a time limit and one JSON result on stdout; running tenant snippets is the module's purpose
    except BaseException as e:  # noqa: BLE001 — MemoryError/SystemExit are the snippet's too
        _emit({"ok": False, "error": f"reward snippet failed to load: {_exc_text(e)}"})
        return
    fn = ns.get("reward")
    if not callable(fn):
        _emit({"ok": False,
               "error": "snippet must define a function `reward(response, ground_truth)`"})
        return

    results: list[dict[str, Any]] = []
    for pair in pairs:
        resp = pair[0] if len(pair) > 0 else ""
        gt = pair[1] if len(pair) > 1 else ""
        try:
            val = float(fn(resp or "", gt or ""))
            if val != val or val in (float("inf"), float("-inf")):  # NaN/inf guard
                val = 0.0
            results.append({"score": max(0.0, min(1.0, val))})
        except BaseException as e:  # noqa: BLE001 — one raising sample is reported, not fatal
            # BaseException, not Exception: a `raise SystemExit` inside reward()
            # would otherwise unwind the child silently and void the whole batch's
            # results. The child is disposable, so there is nothing to protect by
            # letting it through — and one bad row must not lose the other rows.
            results.append({"error": _exc_text(e)})
    _emit({"ok": True, "results": results})


if __name__ == "__main__":  # pragma: no cover — child process only
    _run_child()
