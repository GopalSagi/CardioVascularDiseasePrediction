FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY baseline.py test_baseline.py ./
CMD ["python", "-m", "unittest", "-v"]
