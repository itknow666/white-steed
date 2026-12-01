#!/usr/bin/env bash
set -u
W=/root/autodl-tmp/work
V=$W/venv/bin/python
cd $W && $V sig_remote.py 2>&1 | tail -18
cd $W/pkg_v4 && sha256sum model.pt config.json inference.py | tee SHA256SUMS.txt
date '+%H:%M'
