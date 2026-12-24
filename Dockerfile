# The paper trial only (market_maker/paper_trial.py), for a NAS or any machine that is always on.
FROM python:3.13-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1
RUN pip install --no-cache-dir numpy==2.2.3 pandas==2.2.3 requests tzdata
COPY market_maker/__init__.py market_maker/costs.py market_maker/daily.py market_maker/paper_trial.py market_maker/
# Unhealthy when the service hasn't had a successful look at the clock for 45 minutes.
HEALTHCHECK --interval=5m --start-period=5m CMD ["python", "-c", "import os,sys,time; sys.exit(time.time() - os.path.getmtime('data/paper_trial.alive') > 2700)"]
CMD ["python", "-m", "market_maker.paper_trial", "serve"]
