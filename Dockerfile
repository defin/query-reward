FROM python:3.13-slim-trixie
# CPU-only torch wheel; installed in one layer so rebuilds reuse the cache
# instead of downloading torch and transformers again.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir transformers
WORKDIR /app
COPY bench.py .
CMD ["python", "bench.py"]
