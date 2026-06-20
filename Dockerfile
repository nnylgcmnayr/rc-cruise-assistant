FROM python:3.12-slim

WORKDIR /app

# Install dependencies before copying the rest of the code so Docker can
# cache this layer and skip reinstalling on code-only changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Cloud Run injects PORT at runtime; Streamlit must listen on it.
ENV PORT=8080

EXPOSE 8080

CMD streamlit run app.py \
    --server.port=$PORT \
    --server.address=0.0.0.0 \
    --server.headless=true
