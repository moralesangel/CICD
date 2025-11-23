FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY tests/ tests/

# Default command to run tests, then train
CMD ["sh", "-c", "pytest tests/ && python src/train.py"]
