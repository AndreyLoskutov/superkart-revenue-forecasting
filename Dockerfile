# SuperKart Revenue Prediction - Streamlit app container
#
# Primary portfolio app entry point:
#   streamlit run app/streamlit_app.py
#
# Build:
#   docker build -t superkart-streamlit .
# Run:
#   docker run -p 8501:8501 superkart-streamlit

FROM python:3.10-slim

RUN useradd -m -u 1000 appuser

WORKDIR /app

COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

COPY src/ ./src/
COPY app/ ./app/
COPY models/ ./models/

RUN chown -R appuser:appuser /app

USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" \
    || exit 1

CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
