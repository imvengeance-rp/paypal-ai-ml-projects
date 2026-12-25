FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml .
COPY src ./src
RUN pip install --no-cache-dir .
COPY data ./data
CMD ["python","-m","llm_eval.run","--input","data/eval_cases.jsonl","--output","outputs/report.json"]