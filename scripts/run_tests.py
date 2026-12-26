"""Run each test file in its own pytest subprocess and report a summary."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
from typing import List, Set, Tuple


def _summary_line(stdout: str, stderr: str) -> str:
    for text in (stdout, stderr):
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if lines:
            return lines[-1]
    return '(no output)'


def _load_collect_ignore(repo_root: Path) -> Set[str]:
    conftest_path = repo_root / 'tests' / 'conftest.py'
    if not conftest_path.exists():
        return set()
    spec = importlib.util.spec_from_file_location('_tests_conftest', conftest_path)
    if spec is None or spec.loader is None:
        return set()
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return {str(name) for name in getattr(module, 'collect_ignore', ())}


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    test_files = sorted((repo_root / 'tests').glob('test_*.py'))
    if not test_files:
        print('No test files found.', file=sys.stderr)
        return 1

    ignored = _load_collect_ignore(repo_root)
    env = os.environ.copy()
    env.setdefault('QT_QPA_PLATFORM', 'offscreen')
    env.setdefault('PYTHONIOENCODING', 'utf-8')
    if sys.platform == 'win32' and 'QT_QPA_FONTDIR' not in env:
        win_fonts = Path(os.environ.get('WINDIR', r'C:\Windows')) / 'Fonts'
        if win_fonts.is_dir():
            env['QT_QPA_FONTDIR'] = str(win_fonts)

    passed: List[str] = []
    skipped: List[str] = []
    failed: List[Tuple[str, int, str]] = []

    for test_file in test_files:
        rel_path = test_file.relative_to(repo_root).as_posix()
        if test_file.name in ignored:
            skipped.append(rel_path)
            print(f'SKIP: {rel_path} -> ignored by tests/conftest.py', flush=True)
            continue

        proc = subprocess.run(
            [sys.executable, '-m', 'pytest', '-q', str(test_file)],
            cwd=repo_root,
            env=env,
            capture_output=True,
            encoding='utf-8',
            errors='replace',
        )
        summary = _summary_line(proc.stdout, proc.stderr)
        if proc.returncode == 0:
            passed.append(rel_path)
            print(f'PASS: {rel_path} -> {summary}', flush=True)
        else:
            failed.append((rel_path, proc.returncode, summary))
            print(f'FAIL ({proc.returncode}): {rel_path} -> {summary}', flush=True)

    print(
        f'\nSummary: {len(passed)} passed, {len(skipped)} skipped, {len(failed)} failed '
        f'(total {len(test_files)} files)',
        flush=True,
    )
    if failed:
        print('Failed test files:', flush=True)
        for rel_path, code, summary in failed:
            print(f'  - {rel_path} (exit {code}): {summary}', flush=True)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
