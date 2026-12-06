# İTÜ Yönetmelik Asistanı - API imajı
FROM python:3.12-slim

# uv'yi resmi imajından kopyala (pip'ten çok daha hızlı kurulum)
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    HF_HOME=/models \
    PYTHONUNBUFFERED=1

# 1) Önce sadece bağımlılıkları kur: kod değişince bu katman cache'ten gelir, yeniden kurulmaz.
#    --mount=type=cache: uv'nin indirme cache'i imaja girmez (yoksa paketler imajda iki kez durur),
#    ama sonraki build'lerde tekrar kullanılır.
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# 2) Sonra kodu kopyala ve projeyi kur
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

EXPOSE 8000
CMD ["uv", "run", "--no-sync", "uvicorn", "itu_rag_asistan.api:app", "--host", "0.0.0.0", "--port", "8000"]
