FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir trajectory-sdk==0.11.5
COPY harness.py blind.py tasks.json /app/
COPY images/ /app/images/
