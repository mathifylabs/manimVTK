# The referee: one pinned environment whose test verdict counts, locally and in CI.
# It holds dependencies only. The source is mounted at run time (see scripts/referee.sh).

# The list of dependencies without the version of manimvtk itself. Otherwise a new version
# number alone would install everything again.
FROM python:3.12-slim-trixie AS dependencies
WORKDIR /deps
COPY pyproject.toml uv.lock ./
RUN sed -i '0,/^version = /s/^version = .*/version = "0"/' pyproject.toml \
    && sed -i '/^name = "manimvtk"$/{n;s/^version = .*/version = "0"/}' uv.lock

FROM python:3.12-slim-trixie

# Skip manuals: they are most of the size of a LaTeX installation.
RUN printf 'path-exclude=/usr/share/%s/*\n' doc man info locale texlive/texmf-dist/doc texmf/doc \
        > /etc/dpkg/dpkg.cfg.d/no-docs \
    && apt-get update -qq \
    && apt-get install --no-install-recommends -y \
        build-essential pkg-config git ffmpeg ghostscript \
        libcairo2-dev libpango1.0-dev libffi-dev \
        libglut-dev libgl1-mesa-dri libegl1 xvfb xauth \
        fonts-noto-core \
        texlive-latex-base texlive-latex-recommended texlive-latex-extra \
        texlive-fonts-recommended texlive-science \
        texlive-xetex texlive-lang-greek cm-super dvisvgm tipa \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.9.17 /uv /usr/local/bin/uv

ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_LINK_MODE=copy LIBGL_ALWAYS_SOFTWARE=1 \
    PATH=/opt/venv/bin:$PATH PYTHONIOENCODING=utf8 MANIMVTK_REFEREE=1
WORKDIR /deps
COPY --from=dependencies /deps/ ./
RUN uv sync --frozen --no-cache --no-install-project --extra vtk --extra scientific --extra jupyterlab \
    && uv pip install --no-cache --python /opt/venv/bin/python hatchling editables
# The browsers that judge the web viewer, with the system libraries they need.
ENV PLAYWRIGHT_BROWSERS_PATH=/opt/browsers
RUN playwright install --with-deps chromium firefox webkit \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /work
