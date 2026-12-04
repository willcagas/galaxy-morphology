FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir trajectory-sdk==0.11.5
COPY tasks.json harness.py decision_harness.py /app/
COPY images.tar /tmp/images.tar
RUN mkdir -p /app/images && tar -xf /tmp/images.tar -C /app/images && rm /tmp/images.tar
