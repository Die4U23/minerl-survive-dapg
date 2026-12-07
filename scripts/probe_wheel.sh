#!/usr/bin/env bash
set -euo pipefail
wheel=$(realpath "${1:?provide course wheel path}")
[[ -f "$wheel" && $(basename "$wheel") == minerl-0.4.4-cp38-cp38-linux_x86_64.whl ]]
script=$(realpath "$(dirname "$0")/probe_instance.py")
root=$HOME/minecraft-sprint
export PATH="$root/mc38/bin:$PATH" TMPDIR="$root/tmp" GRADLE_USER_HOME="$root/gradle" MINERL_GRADLE_USER_HOME="$root/gradle"
export PYTHONDONTWRITEBYTECODE=1 JAVA_HOME=/usr/lib/jvm/java-8-openjdk-amd64
cd "$root"
python -m pip install "$wheel"
xvfb-run -a python "$script" --env minerl
