"""Check files Git would publish; no data or ML dependencies required."""
import ast
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    raw = subprocess.check_output(
        ['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z'], cwd=ROOT
    ).decode('utf-8')
    paths = sorted(set(filter(None, raw.split('\0'))))
    failures = []
    total = 0
    # Report paths and rule names, never matched credentials.
    patterns = {
        'private_key': re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),
        'github_token': re.compile(r'\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})\b'),
        'openai_key': re.compile(r'\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{32,}\b'),
        'aws_key': re.compile(r'\b(?:AKIA|ASIA)[A-Z0-9]{16}\b'),
    }
    for name in paths:
        p = ROOT / name
        if not p.is_file():
            continue
        total += p.stat().st_size
        if p.stat().st_size > 10 * 1024 * 1024:
            failures.append((name, 'file_over_10_MiB'))
        if p.suffix in {'.py', '.md', '.json', '.csv', '.txt', '.ps1', ''}:
            text = p.read_text('utf-8-sig')
            if p.suffix == '.py':
                ast.parse(text, filename=name)
            if p.suffix == '.json':
                json.loads(text)
            for label, pattern in patterns.items():
                if pattern.search(text):
                    failures.append((name, label))
    print(f'Publishable files: {len(paths)}; size: {total / 1024 / 1024:.2f} MiB')
    for name, rule in failures:
        print(f'FAIL {rule}: {name}')
    if failures:
        raise SystemExit(1)
    print('Python syntax, JSON, file sizes and known secret formats: OK')
    print('This focused scan cannot guarantee absence of every possible secret format.')


if __name__ == '__main__':
    main()
