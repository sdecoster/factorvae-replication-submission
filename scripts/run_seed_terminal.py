"""Run one fixed-configuration seed, then evaluate it, in the current terminal."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
from run_remaining_seeds import ROOT, commands, digest


def check_not_running(seed):
    # Fail closed if the process list cannot be inspected.
    output = subprocess.check_output(['ps', '-axo', 'pid,command'], text=True)
    for row in output.splitlines()[1:]:
        parts = row.strip().split(None, 1)
        if len(parts) != 2 or int(parts[0]) == os.getpid():
            continue
        command = parts[1]
        # caffeinate repeats the supervised command in its own argv. Match
        # actual Python processes, not helpers or shells quoting that command.
        executable = Path(command.split(None, 1)[0]).name.lower()
        if not re.fullmatch(r'python(?:\d+(?:\.\d+)*)?(?:-intel64)?', executable):
            continue
        trainer = 'factorvae.train' in command and re.search(r'runs/full_seed' + str(seed) + r'(?:\s|$)', command)
        wrapper = re.search(r'run_seed_terminal\.py\s+' + str(seed) + r'(?:\s|$)', command)
        if trainer or wrapper:
            raise RuntimeError(f'Seed {seed} already has an active process (PID {parts[0]}). Use its existing terminal.')


def prepare_output(seed, restart_incomplete=False, dry_run=False):
    path = ROOT/f'runs/full_seed{seed}'
    test = ROOT/f'runs/full_seed{seed}_test'
    if test.exists():
        raise FileExistsError(f'Evaluation output already exists: {test}; inspect before restarting')
    if not dry_run:
        check_not_running(seed)
    if not path.exists():
        return
    if not restart_incomplete:
        raise FileExistsError(f'Output already exists: {path}. For a stopped config-only attempt, use --restart-incomplete.')
    files = {p.name for p in path.iterdir()}
    if files - {'config.json'}:
        raise FileExistsError(f'{path} contains more than a configuration; refusing to restart. Preserve and inspect its progress first.')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    destination = ROOT/'runs/interrupted'/f'full_seed{seed}_config_only_{stamp}'
    if dry_run:
        print(f'Would preserve {path} at {destination}; no files moved', flush=True)
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        path.rename(destination)
        print(f'Preserved incomplete attempt at {destination}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('seed', type=int, choices=[0, 1])
    parser.add_argument('--device', choices=['mps', 'cpu', 'cuda'], default='mps')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--restart-incomplete', action='store_true',
                        help='Preserve and restart a stopped run containing only config.json; never overwrite progress')
    args = parser.parse_args()
    os.chdir(ROOT)
    config = json.loads((ROOT/'runs/full_seed42/config.json').read_text())
    if digest(ROOT/config['cache']/'manifest.json') != config['manifest_sha256']:
        raise ValueError('Feature cache differs from the reference run')
    for name, expected in config['source_sha256'].items():
        if digest(ROOT/'factorvae'/name) != expected:
            raise ValueError(f'Source differs from the reference run: {name}')
    prepare_output(args.seed, args.restart_incomplete, args.dry_run)
    for stage, command in zip(('training', 'evaluation'), commands(config, args.seed, args.device)):
        print(' '.join(command), flush=True)
        if args.dry_run:
            continue
        logs = ROOT/'runs/terminal_logs'
        logs.mkdir(exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        log_path = logs/f'seed{args.seed}_{stage}_{stamp}.log'
        print(f'Terminal output also saved to {log_path}', flush=True)
        with log_path.open('x') as log:
            with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
                for line in process.stdout:
                    print(line, end='', flush=True)
                    log.write(line)
                    log.flush()
                returncode = process.wait()
        if returncode:
            raise RuntimeError(f'{stage} exited with code {returncode}. Diagnostic log: {log_path}')


if __name__ == '__main__':
    main()
