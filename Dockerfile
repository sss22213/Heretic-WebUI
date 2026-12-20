# syntax=docker/dockerfile:1.7
FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime AS llama-cpp-builder

ARG DEBIAN_FRONTEND=noninteractive
ARG LLAMA_CPP_REF=22089e2be17c78565b3a63f3d3a2285ff008f83e
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential cmake git \
    && rm -rf /var/lib/apt/lists/*
RUN git init /opt/llama.cpp \
    && cd /opt/llama.cpp \
    && git remote add origin https://github.com/ggml-org/llama.cpp.git \
    && git fetch --depth 1 origin "${LLAMA_CPP_REF}" \
    && git checkout --detach FETCH_HEAD \
    && cmake -S . -B build \
        -DGGML_CUDA=OFF \
        -DBUILD_SHARED_LIBS=OFF \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_SERVER=OFF \
        -DLLAMA_BUILD_TOOLS=ON \
        -DCMAKE_BUILD_TYPE=Release \
    && cmake --build build --config Release --target llama-quantize llama-gguf-split -j 4 \
    && cp build/bin/llama-quantize build/bin/llama-gguf-split /tmp/ \
    && git rev-parse HEAD > REVISION \
    && rm -rf .git build \
    && mkdir -p build/bin \
    && mv /tmp/llama-quantize /tmp/llama-gguf-split build/bin/

FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime

ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
    && apt-get install -y --no-install-recommends git curl gosu libgomp1 openssh-server \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY upstream-heretic /app/upstream-heretic
COPY requirements-web.txt /app/requirements-web.txt
COPY requirements-gguf.txt /app/requirements-gguf.txt
COPY requirements-eval.txt /app/requirements-eval.txt
COPY --from=llama-cpp-builder /opt/llama.cpp /opt/llama.cpp
RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir -e /app/upstream-heretic \
    && python -m pip install --no-cache-dir -r /app/requirements-gguf.txt \
    && python -m pip install --no-cache-dir -r /app/requirements-web.txt \
    && python -m pip install --no-cache-dir -r /app/requirements-eval.txt

# Qwen4 MoE models need Transformers 5.26, which in turn needs
# huggingface-hub 2.x. Heretic (and requirements-web.txt) still pin
# huggingface-hub 1.x, so pip cannot resolve the two together; the newer pair
# is installed over those pins instead, and pip reports the conflict with
# heretic-llm without failing. huggingface-hub 2.x downloads through httpx2,
# which can only decode Brotli responses with brotli>=1.2: the base image
# ships 1.1, and pip leaves an optional dependency alone, so every compressed
# download would fail without the explicit upgrade.
# Upstream Heretic is archived, so its pin will not move; this step stays for
# as long as the image needs a Transformers release newer than that pin allows.
RUN python -m pip install --no-cache-dir \
        "transformers[kernels]>=5.26,<6" "huggingface-hub>=2.4,<3" "brotli>=1.2"

# Packages imported by the custom code some model repositories ship. Before
# running such code Transformers checks that everything the file imports is
# installed, including imports only an optional code path uses: Qwen4's
# tokenizer needs tiktoken (which Heretic already installs) and names xgrammar
# in a hook for another serving stack.
RUN python -m pip install --no-cache-dir "xgrammar>=0.2,<0.3"

COPY app /app/app
COPY patches /app/patches
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN mkdir -p /data/jobs /data/checkpoints /outputs /models \
    && groupadd --gid 10001 appuser \
    && useradd --create-home --uid 10001 --gid appuser appuser \
    && chown -R appuser:appuser /app /data /outputs /models \
    && chmod +x /usr/local/bin/entrypoint.sh

# Transformers 5.26 swaps layers for Hub kernels on every model load unless
# told otherwise. Those compile through Triton, which needs a C compiler this
# runtime image does not have, and each load asks the Hub which kernel
# publishers to trust, so a rate-limited or offline Hub fails the load too.
# Heretic hooks and rewrites the stock PyTorch modules anyway.
ENV APP_DATA_DIR=/data \
    APP_OUTPUT_DIR=/outputs \
    USE_HUB_KERNELS=NO \
    HF_HOME=/data/huggingface \
    LLAMA_CPP_DIR=/opt/llama.cpp \
    PUID=1000 \
    PGID=1000 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl --fail http://127.0.0.1:8000/api/health || exit 1
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
