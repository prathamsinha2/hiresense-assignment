#!/bin/sh
# One command: all tests (offline, no API key needed).
cd "$(dirname "$0")" && python3 -m unittest discover -s tests -v 2>&1 | tail -n 8
