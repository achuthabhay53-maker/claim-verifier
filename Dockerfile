FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY find_papers.py evidence.py verify.py api.py ./
# Keys come from the environment (API_KEYS, VERTEX_API_KEY, S2_API_KEY); never bake them into the image.
EXPOSE 8000
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
