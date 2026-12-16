#!/bin/sh
# Run a command against this checkout in the referee environment.
#   scripts/referee.sh                    run the whole test suite
#   scripts/referee.sh pytest tests/spec  run something else
# The container gets a copy of the files that git tracks or would track, so a run cannot
# change your checkout and never sees ignored files.
# Anything written to /out lands in ./referee-out on the host.
set -eu
cd "$(dirname "$0")/.."
docker build -q -t manimvtk-referee -f docker/referee.Dockerfile . >/dev/null
mkdir -p referee-out
[ $# -gt 0 ] || set -- pytest tests --no-cov -q

git ls-files -z --cached --others --exclude-standard |
    xargs -0 sh -c 'for f; do [ ! -e "$f" ] || printf "%s\0" "$f"; done' sh |
    COPYFILE_DISABLE=1 tar --null -T - -cf - |
    docker run --rm -i --init -v "$PWD/referee-out:/out" manimvtk-referee sh -c '
        tar -xf - 2>/dev/null
        uv pip install -q --python /opt/venv/bin/python --no-deps --no-build-isolation -e .
        exec xvfb-run -a -s "-screen 0 1280x1024x24" "$@" </dev/null' referee "$@"
