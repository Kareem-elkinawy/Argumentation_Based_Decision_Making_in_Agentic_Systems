FROM python:3.12-alpine

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY project/ .

ENV PORT=5000
EXPOSE 5000

CMD ["python", "ui_server.py"]
