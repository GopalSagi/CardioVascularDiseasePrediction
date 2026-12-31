FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY baseline.py test_baseline.py api.py test_api.py example.json ./
EXPOSE 8000
CMD ["python", "-m", "unittest", "-v"]
