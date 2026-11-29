#!/usr/bin/env bash
# Starts the Power-saver check app.
# The first time, it installs the Python libraries it needs (1 to 2 minutes).

cd "$(dirname "$0")/deployment" || exit 1

# Ubuntu doesn't include these two Python parts by default
if ! python3 -c "import tkinter, ensurepip" 2>/dev/null; then
    echo "Python needs two extra packages first. Run this, then start the app again:"
    echo "    sudo apt install python3-tk python3-venv"
    exit 1
fi

if [ ! -f .venv/installed.txt ]; then
    echo "First start: installing what the app needs..."
    if ! (python3 -m venv .venv && .venv/bin/pip install --quiet -r requirements-app.txt); then
        echo "The install didn't work. Check your internet connection and try again."
        rm -rf .venv
        exit 1
    fi
    touch .venv/installed.txt
fi

exec .venv/bin/python desktop_app.py
