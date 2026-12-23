#!/bin/sh
# Milky launcher for macOS / Linux.
# First run creates .venv and installs dependencies; later runs start straight away.
# Any arguments are passed through, e.g.  ./milky.sh --audio --gpu
set -e
cd "$(dirname "$0")"

VPY=.venv/bin/python
ok() { "$1" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; }

if ! ok "$VPY"; then
    PY=
    for c in python3 python; do
        if command -v "$c" >/dev/null 2>&1 && ok "$c"; then PY=$c; break; fi
    done
    if [ -z "$PY" ]; then
        echo "Milky needs Python 3.10 or newer. Install it from https://www.python.org/downloads/" >&2
        echo "or your package manager (e.g. brew install python / sudo apt install python3), then re-run." >&2
        exit 1
    fi
    echo "Setting up Milky (first run only)..."
    rm -rf .venv
    "$PY" -m venv .venv || {
        echo "Could not create a virtual environment. On Debian/Ubuntu: sudo apt install python3-venv" >&2
        exit 1
    }
fi

if ! cmp -s requirements.txt .venv/.milky-req; then
    echo "Installing Milky's dependencies..."
    "$VPY" -m pip install --disable-pip-version-check -r requirements.txt
    cp requirements.txt .venv/.milky-req
fi

exec "$VPY" milky.py "$@"
