FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.9.30 /uv /usr/local/bin/uv
WORKDIR /app
# Include the entire staged tree so verification sees unexpected files too.
COPY BUILD_MANIFEST.json ./
COPY . ./
RUN python scripts/docker_context.py --verify --source /app
RUN uv sync --frozen --no-dev

FROM python:3.12-slim
WORKDIR /app
RUN useradd --create-home juncommerce && install -d -m 0700 -o juncommerce /home/juncommerce/research /home/juncommerce/operations
COPY --from=build /app/.venv .venv/
COPY --from=build --chown=0:juncommerce --chmod=0550 /app/src src/
COPY --from=build --chown=0:juncommerce --chmod=0550 /app/data/golden data/golden/
COPY --from=build --chown=0:juncommerce --chmod=0550 /app/migrations migrations/
ENV PATH="/app/.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1
USER juncommerce
EXPOSE 8000
CMD ["uvicorn", "jun_commerce.interfaces.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
