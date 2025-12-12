FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY llm_inference_opt ./llm_inference_opt

EXPOSE 8000
CMD ["uvicorn", "llm_inference_opt.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
