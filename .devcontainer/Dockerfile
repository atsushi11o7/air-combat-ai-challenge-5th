FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04

ARG DEBIAN_FRONTEND=noninteractive
ENV PIP_ROOT_USER_ACTION=ignore \
    PYTHONPATH=/workspace \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON=/usr/bin/python3.10 \
    UV_PYTHON_DOWNLOADS=never \
    PATH=/opt/venv/bin:/root/.local/bin:${PATH}

# シミュレータ(libCore.so)は libpython3.10.so にリンクされているため、
# uv管理のPython(libpython静的リンク)ではなくOS標準の python3.10 を使う
# cmake: r8_contest_sample 等のC++プラグインのビルド用
# zip: 提出用zipの作成
# xvfb / freeglut3-dev: replay.py による対戦動画の作成用
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    build-essential \
    cmake \
    zip \
    python3.10 \
    python3.10-dev \
    xvfb \
    freeglut3-dev \
 && rm -rf /var/lib/apt/lists/*

# GitHub CLI
RUN mkdir -p -m 755 /etc/apt/keyrings \
 && curl -fsSL https://cli.github.com/packages/githubcli-archive-keyring.gpg \
      -o /etc/apt/keyrings/githubcli-archive-keyring.gpg \
 && chmod go+r /etc/apt/keyrings/githubcli-archive-keyring.gpg \
 && echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/githubcli-archive-keyring.gpg] https://cli.github.com/packages stable main" \
      > /etc/apt/sources.list.d/github-cli.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends gh \
 && rm -rf /var/lib/apt/lists/*

# uv インストール
RUN curl -LsSf https://astral.sh/uv/install.sh | sh

WORKDIR /workspace

# layer cache 用に依存定義を先にコピー
COPY pyproject.toml ./
COPY uv.loc[k] ./
# シミュレータ本体と依存プラグインのビルド済みwhl(pyproject.toml からパス参照)
COPY data/raw/simulator_dist/dist/linux ./data/raw/simulator_dist/dist/linux

# uv で依存をインストール
# キャッシュマウントでuvのダウンロード/ビルドキャッシュをホストに永続化
RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked \
    if [ -f uv.lock ]; then \
        uv sync --frozen --no-install-project; \
    else \
        uv sync --no-install-project; \
    fi

# Jupyter カーネル登録
RUN /opt/venv/bin/python -m ipykernel install \
    --name air-combat \
    --display-name "Python (air-combat)" \
    --sys-prefix

# Claude Code
RUN curl -fsSL https://claude.ai/install.sh | bash

# Codex CLI
RUN curl -fsSL https://chatgpt.com/codex/install.sh | sh

CMD ["bash"]
