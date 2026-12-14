#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
for py in .venv/bin/python python3.11 python3.12 python3; do
  if command -v "$py" >/dev/null && "$py" -c 'import sys; assert sys.version_info[:2] in [(3,11),(3,12)]' 2>/dev/null; then
    exec "$py" -X utf8 lianmo.py "$@"
  fi
done
echo 'Install Python 3.11 or 3.12 first.' >&2
exit 1
