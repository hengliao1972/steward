FROM steward-ci-base:arm64
COPY wheels/ /wheels/
RUN python -m pip install --no-index --no-cache-dir /wheels/*.whl && python -m pip check
COPY uv.lock pyproject.toml /opt/locked/
RUN chmod 644 /opt/locked/* && chmod 755 /opt/locked
ENV HOME=/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1 \
    PYTHONPATH=/tmp/steward/src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
    LIBGL_ALWAYS_SOFTWARE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=4 \
    STEWARD_TEST_AGILEX_USD=1
USER 65534:65534
WORKDIR /tmp
