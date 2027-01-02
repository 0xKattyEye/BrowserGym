import dataclasses

from browsergym.experiments.loop import (
    AbstractAgentArgs,
    EnvArgs,
    ExpArgs,
    _move_old_exp,
)


@dataclasses.dataclass
class _DummyAgentArgs(AbstractAgentArgs):
    def make_agent(self):
        raise NotImplementedError


def test_move_old_exp_noop_when_missing(tmp_path):
    missing = tmp_path / "2027-01-01_exp"
    _move_old_exp(missing)
    assert list(tmp_path.iterdir()) == []


def test_move_old_exp_first_rename_uses_underscore_prefix(tmp_path):
    exp_dir = tmp_path / "2027-01-01_exp"
    exp_dir.mkdir()
    (exp_dir / "run.txt").write_text("first")

    _move_old_exp(exp_dir)

    assert not exp_dir.exists()
    moved = tmp_path / "_2027-01-01_exp"
    assert moved.is_dir()
    assert (moved / "run.txt").read_text() == "first"


def test_move_old_exp_repeated_reruns_avoid_collision(tmp_path):
    exp_dir = tmp_path / "2027-01-01_exp"

    for idx in range(3):
        exp_dir.mkdir()
        (exp_dir / "run.txt").write_text(f"run-{idx}")
        _move_old_exp(str(exp_dir))
        assert not exp_dir.exists()

    assert (tmp_path / "_2027-01-01_exp" / "run.txt").read_text() == "run-0"
    assert (tmp_path / "_2027-01-01_exp_1" / "run.txt").read_text() == "run-1"
    assert (tmp_path / "_2027-01-01_exp_2" / "run.txt").read_text() == "run-2"


def test_move_old_exp_does_not_overwrite_empty_dir(tmp_path):
    exp_dir = tmp_path / "exp"
    backup_empty = tmp_path / "_exp"
    backup_empty.mkdir()

    exp_dir.mkdir()
    (exp_dir / "marker").write_text("new")
    _move_old_exp(exp_dir)

    assert backup_empty.is_dir()
    assert list(backup_empty.iterdir()) == []
    assert (tmp_path / "_exp_1" / "marker").read_text() == "new"


def test_move_old_exp_handles_file_and_symlink_collision(tmp_path):
    exp_dir = tmp_path / "exp"
    (tmp_path / "_exp").write_text("file-collision")
    (tmp_path / "_exp_1").symlink_to(tmp_path / "nonexistent_target")

    exp_dir.mkdir()
    (exp_dir / "marker").write_text("real-run")
    _move_old_exp(exp_dir)

    assert (tmp_path / "_exp").read_text() == "file-collision"
    assert (tmp_path / "_exp_1").is_symlink()
    assert (tmp_path / "_exp_2" / "marker").read_text() == "real-run"


def test_exp_args_prepare_repeated_rerun_succeeds(tmp_path, monkeypatch):
    dirs = iter([tmp_path / "run_exp", tmp_path / "run_exp", tmp_path / "run_exp_new"])
    monkeypatch.setattr(
        ExpArgs, "_make_dir", lambda self, exp_root: setattr(self, "exp_dir", next(dirs))
    )

    exp_args = ExpArgs(
        agent_args=_DummyAgentArgs(),
        env_args=EnvArgs(task_name="miniwob.click-test", task_seed=42),
    )
    exp_args.prepare(tmp_path)
    (exp_args.exp_dir / "result_a.txt").write_text("a")

    # Second prepare on same ExpArgs (first re-run: run_exp -> _run_exp)
    exp_args.prepare(tmp_path)
    (exp_args.exp_dir / "result_b.txt").write_text("b")

    # Third prepare when primary backup _run_exp already exists (run_exp -> _run_exp_1)
    exp_args.prepare(tmp_path)

    assert (tmp_path / "_run_exp" / "result_a.txt").read_text() == "a"
    assert (tmp_path / "_run_exp_1" / "result_b.txt").read_text() == "b"
    assert exp_args.exp_dir == tmp_path / "run_exp_new"
    assert (exp_args.exp_dir / "exp_args.pkl").is_file()
