import importlib.util
from pathlib import Path
import sys
import pytest

scripts = Path(__file__).parents[1]/'scripts'
sys.path.insert(0, str(scripts))
import run_seed_terminal as terminal
sys.path.pop(0)


@pytest.fixture
def stopped(tmp_path, monkeypatch):
    monkeypatch.setattr(terminal, 'ROOT', tmp_path)
    monkeypatch.setattr(terminal, 'check_not_running', lambda seed: None)
    path = tmp_path/'runs/full_seed0'
    path.mkdir(parents=True)
    (path/'config.json').write_text('{}')
    return path


def test_restart_preserves_config(stopped):
    terminal.prepare_output(0, restart_incomplete=True)
    assert not stopped.exists()
    assert len(list((terminal.ROOT/'runs/interrupted').glob('*/config.json'))) == 1


def test_progress_is_never_moved(stopped):
    (stopped/'best.pt').write_bytes(b'checkpoint')
    with pytest.raises(FileExistsError, match='more than a configuration'):
        terminal.prepare_output(0, restart_incomplete=True)
    assert (stopped/'best.pt').exists()


def test_dry_run_does_not_move(stopped):
    terminal.prepare_output(0, restart_incomplete=True, dry_run=True)
    assert stopped.exists()


def test_active_process_blocks_restart(stopped, monkeypatch):
    def active(seed):
        raise RuntimeError('active process')
    monkeypatch.setattr(terminal, 'check_not_running', active)
    with pytest.raises(RuntimeError, match='active process'):
        terminal.prepare_output(0, restart_incomplete=True)
    assert stopped.exists()


def test_process_inspection_detects_trainer(monkeypatch):
    monkeypatch.setattr(terminal.subprocess, 'check_output', lambda *a, **k:
                        'PID COMMAND\n987654 python -m factorvae.train --output runs/full_seed0 --seed 0\n')
    with pytest.raises(RuntimeError, match='987654'):
        terminal.check_not_running(0)
    terminal.check_not_running(1)


def test_caffeinate_helper_is_not_a_duplicate(monkeypatch):
    monkeypatch.setattr(terminal.subprocess, 'check_output', lambda *a, **k:
        'PID COMMAND\n987654 caffeinate -i .venv311/bin/python scripts/run_seed_terminal.py 0 --restart-incomplete\n')
    terminal.check_not_running(0)


def test_actual_wrapper_still_blocks(monkeypatch):
    monkeypatch.setattr(terminal.subprocess, 'check_output', lambda *a, **k:
        'PID COMMAND\n987654 /usr/local/bin/python3.11 scripts/run_seed_terminal.py 0 --restart-incomplete\n')
    with pytest.raises(RuntimeError, match='987654'):
        terminal.check_not_running(0)


def test_shell_quoting_command_is_not_a_duplicate(monkeypatch):
    monkeypatch.setattr(terminal.subprocess, 'check_output', lambda *a, **k:
        'PID COMMAND\n987654 /bin/zsh -c caffeinate -i .venv311/bin/python scripts/run_seed_terminal.py 0\n')
    terminal.check_not_running(0)
