FROM python:3.11-slim-bookworm
RUN pip install --no-cache-dir numpy==1.26.4 scipy==1.13.1 Pillow==11.3.0 opencv-python-headless==4.11.0.86
COPY worker_boot.py /opt/worker_boot.py
USER 65534:65534
ENTRYPOINT ["python", "-I", "/opt/worker_boot.py"]
