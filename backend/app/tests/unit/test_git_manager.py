"""Tests for the strategy history repo."""

import pytest

from app.autoresearch.git_manager import GitError, GitManager


@pytest.fixture()
def git(tmp_path, monkeypatch):
    # No user-level git identity, as on a fresh machine or CI runner.
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.delenv("GIT_AUTHOR_NAME", raising=False)
    monkeypatch.delenv("GIT_COMMITTER_NAME", raising=False)
    manager = GitManager(tmp_path / "iterations")
    manager.init_repo()
    return manager


def test_commits_work_without_a_configured_git_identity(git):
    git.create_branch("run-a")
    commit = git.commit_iteration(1, "x = 1\n", 0.2, "first", accepted=True)
    assert len(commit) == 40
    assert git.get_strategy_at("HEAD") == "x = 1\n"


def test_only_accepted_iterations_are_tagged(git):
    git.create_branch("run-a")
    git.commit_iteration(1, "x = 1\n", 0.30, "worse", accepted=False)
    git.commit_iteration(2, "x = 2\n", 0.20, "better", accepted=True)
    git.commit_iteration(3, "x = 3\n", 0.10, "best", accepted=True)
    best = git.get_best_iteration()
    assert best["brier"] == pytest.approx(0.10)
    assert best["code"] == "x = 3\n"
    assert best["tag"].endswith("iter-0003-brier-0.1000")


def test_two_runs_in_one_repo_do_not_collide_on_tags(git):
    git.create_branch("run-a")
    git.commit_iteration(1, "x = 1\n", 0.20, "a", accepted=True)
    git.create_branch("run-b")
    git.commit_iteration(1, "x = 2\n", 0.20, "b", accepted=True)
    assert len(git._run(["git", "tag", "-l"]).split()) == 2


def test_a_failed_git_command_raises(git):
    """Regression: non-zero exits used to be logged and ignored."""
    git.create_branch("run-a")
    with pytest.raises(GitError, match="git checkout"):
        git.create_branch("run-a")  # the branch already exists
    with pytest.raises(GitError):
        git.get_strategy_at("no-such-ref")


def test_no_tags_means_no_best_iteration(git):
    assert git.get_best_iteration() is None
