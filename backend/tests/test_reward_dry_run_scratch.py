# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The reward dry run and the store's scratch folder.

The sandbox child of a dry run runs as the backend's own user on the backend's own
local disk. The cloud store keeps a working copy of a key under its scratch root
after the request that asked for it, and a warm AWS Lambda execution environment
serves one user after another. So on Lambda the dry run empties that root in front
of the spawn — the child meets no earlier request's copies — and again behind the
child's end — nothing the child may have laid there stays for a later commit.

No AWS here: the cloud store is built over a stand-in S3 client and its scratch
root is the test's own temp folder; the child is the real one unless a test says
otherwise.
"""
import pytest

from app.reward_functions import RewardError, try_reward

GOOD = ("def reward(response, ground_truth):\n"
        "    return 1.0 if response == ground_truth else 0.0\n")


@pytest.fixture
def cloud_store(tmp_path, monkeypatch):
    """The process-wide store as the hosted deployment builds it — a TenantStore
    over a CloudStore — with a stand-in S3 client and the scratch root in tmp_path.
    Yields (the store, the scratch root)."""
    from app import aws_clients
    from app import store as store_mod

    root = tmp_path / "slm-state"
    monkeypatch.setenv("SLM_STORAGE_BACKEND", "cloud")
    monkeypatch.setenv("SLM_S3_BUCKET", "a-bucket-that-is-never-called")
    monkeypatch.setenv("SLM_SCRATCH_DIR", str(root))
    monkeypatch.setattr(aws_clients, "get_client", lambda *a, **kw: object())
    store_mod.get_store.cache_clear()
    yield store_mod.get_store(), root
    store_mod.get_store.cache_clear()


def _plant(root, rel="users/alice/runs/k1/eval.jsonl"):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"made-up": "row"}\n')
    return path


def test_an_earlier_users_working_copy_is_gone_before_the_child_is_spawned(cloud_store, monkeypatch):
    _store, root = cloud_store
    planted = _plant(root)
    monkeypatch.setenv("AWS_LAMBDA_FUNCTION_NAME", "the-api-function")
    from app import sandbox_runner as sr

    seen = {}
    real = sr.subprocess.Popen

    def spy(argv, **kw):
        seen["copy_at_spawn"] = planted.exists()
        seen["root_at_spawn"] = root.exists()
        return real(argv, **kw)

    monkeypatch.setattr(sr.subprocess, "Popen", spy)
    assert try_reward(GOOD, "a", "a") == 1.0
    assert seen == {"copy_at_spawn": False, "root_at_spawn": False}


def test_what_a_child_laid_under_the_root_is_gone_behind_the_run(cloud_store, tmp_path, monkeypatch):
    """A stand-in for a child that got out: while it "runs", a link to a file
    outside the root and a folder appear under the root. Behind the run both are
    gone, and the file the link pointed at was not followed."""
    _store, root = cloud_store
    outside = tmp_path / "outside.txt"
    outside.write_text("not under the root")
    monkeypatch.setenv("AWS_LAMBDA_FUNCTION_NAME", "the-api-function")
    from app import sandbox_runner as sr

    def child_that_got_out(snippet, pairs, *, timeout):
        laid = root / "users" / "mallory" / "runs" / "k2"
        laid.mkdir(parents=True)
        (laid / "link").symlink_to(outside)
        return sr.SandboxResult(results=[{"score": 1.0}])

    monkeypatch.setattr(sr, "run_snippet", child_that_got_out)
    assert try_reward(GOOD, "a", "a") == 1.0
    assert not root.exists()
    assert outside.read_text() == "not under the root"


def test_a_link_in_the_roots_place_is_removed_and_never_followed(cloud_store, tmp_path):
    store, root = cloud_store
    elsewhere = tmp_path / "elsewhere"
    kept = _plant(elsewhere, "kept.txt")
    root.symlink_to(elsewhere, target_is_directory=True)
    store.empty_scratch()
    assert not root.is_symlink() and not root.exists()
    assert kept.exists()


def test_the_emptying_follows_no_link_out_of_the_root(cloud_store, tmp_path):
    store, root = cloud_store
    elsewhere = tmp_path / "elsewhere"
    kept = _plant(elsewhere, "kept.txt")
    _plant(root)
    (root / "users" / "alice" / "way-out").symlink_to(elsewhere, target_is_directory=True)
    store.empty_scratch()
    assert not root.exists()
    assert kept.exists()


def test_an_empty_or_missing_root_is_no_fault(cloud_store):
    store, root = cloud_store
    store.empty_scratch()          # never materialised
    root.mkdir()
    store.empty_scratch()          # empty
    assert not root.exists()


def test_the_local_store_empties_nothing(temp_store, monkeypatch):
    """The local store's workdir IS the data; there is no scratch to empty, on
    Lambda or off it."""
    store = temp_store.get_store()
    data = store.workdir("runs", "k1") / "train.jsonl"
    data.write_text("a row")
    store.empty_scratch()
    monkeypatch.setenv("AWS_LAMBDA_FUNCTION_NAME", "the-api-function")
    assert try_reward(GOOD, "a", "a") == 1.0
    assert data.read_text() == "a row"


def test_off_lambda_nothing_is_emptied(cloud_store, monkeypatch):
    """A long-lived server may have another request at work in its own copy, so
    only Lambda — one request at a time — empties the root."""
    _store, root = cloud_store
    planted = _plant(root)
    monkeypatch.delenv("AWS_LAMBDA_FUNCTION_NAME", raising=False)
    assert try_reward(GOOD, "a", "a") == 1.0
    assert planted.exists()


def test_the_dry_run_is_refused_when_the_root_cannot_be_emptied_first(cloud_store, monkeypatch):
    """A boundary with a known hole is not one: no child is spawned."""
    store, _root = cloud_store
    monkeypatch.setenv("AWS_LAMBDA_FUNCTION_NAME", "the-api-function")
    from app import sandbox_runner as sr

    def cannot(*a, **kw):
        raise OSError("made-up fault")

    spawned = []
    monkeypatch.setattr(type(store._base), "empty_scratch", cannot)
    monkeypatch.setattr(sr.subprocess, "Popen", lambda *a, **kw: spawned.append(1))
    with pytest.raises(RewardError) as e:
        try_reward(GOOD, "a", "a")
    assert "could not start" in str(e.value) and "was not run" in str(e.value)
    assert "not a fault of the snippet" in str(e.value)
    assert not spawned


def test_the_answer_is_withheld_when_the_root_cannot_be_emptied_behind_the_run(cloud_store, monkeypatch):
    store, _root = cloud_store
    monkeypatch.setenv("AWS_LAMBDA_FUNCTION_NAME", "the-api-function")
    calls = []

    def second_one_fails(self):
        calls.append(1)
        if len(calls) == 2:
            raise OSError("made-up fault")

    monkeypatch.setattr(type(store._base), "empty_scratch", second_one_fails)
    with pytest.raises(RewardError) as e:
        try_reward(GOOD, "a", "a")
    assert len(calls) == 2
    assert "its answer is withheld" in str(e.value)
