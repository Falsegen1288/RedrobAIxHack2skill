FROM python:3.12-slim

WORKDIR /code

# Install system dependencies (e.g. build-essential if needed, but slim python is fine for pre-compiled wheels)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy all demo files into the image
COPY . .

# Expose the port Gradio runs on
EXPOSE 7860

# Set environment variables
ENV PYTHONUNBUFFERED=1

CMD ["python", "app.py"]
