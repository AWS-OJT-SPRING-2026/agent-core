FROM public.ecr.aws/docker/library/python:3.10-slim

WORKDIR /app

# Cài đặt dependencies hệ thống cần thiết cho psycopg2-binary
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc libpq-dev && \
    rm -rf /var/lib/apt/lists/*

# Copy file cấu hình dependencies
COPY pyproject.toml .

# Cài đặt thư viện Python
RUN pip install --no-cache-dir .

# Copy source code
COPY src/ /app/src/

# Thiết lập biến môi trường
ENV PYTHONPATH=/app/src

# Mở cổng 8080 (AgentCore mặc định)
EXPOSE 8080

# Khởi chạy ứng dụng
CMD ["python", "-u", "src/main.py"]
