FROM python:3.12-slim

ARG HTTP_PROXY
ARG HTTPS_PROXY

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY ocs_portal ./ocs_portal
COPY ocs_followup.py ocs_followup.yaml run_ocs_portal.py config.yaml ./

ENV OCS_PORTAL_HOST=0.0.0.0 \
    OCS_PORTAL_PORT=5050 \
    OCS_SSL_VERIFY=0 \
    DATABASE_URL=postgresql://ocs:ocs@db:5432/ocs_portal \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

EXPOSE 5050

CMD ["python", "run_ocs_portal.py"]
