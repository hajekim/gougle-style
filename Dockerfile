FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 \
    && pip install --no-cache-dir \
        numpy==1.26.4 \
        pandas==2.2.3 \
        scipy==1.14.1 \
        scikit-learn==1.5.2 \
        lightgbm==4.5.0 \
        implicit==0.7.2 \
        fastapi==0.115.6 \
        uvicorn==0.32.1 \
        pydantic==2.10.3 \
        redis==5.2.1 \
        requests==2.32.3 \
        pillow==11.0.0

COPY style_data ./style_data
COPY style_models ./style_models
COPY style_decision ./style_decision
COPY style_api ./style_api
COPY eval ./eval

RUN useradd --create-home --shell /bin/bash appuser
USER appuser

EXPOSE 8080
CMD ["uvicorn", "style_api.server:app", "--host", "0.0.0.0", "--port", "8080"]
