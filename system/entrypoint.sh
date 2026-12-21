#!/bin/sh
set -e

python manage.py migrate --noinput
PORT_NUM="${PORT:-8000}"
exec gunicorn myProject.wsgi:application --bind "0.0.0.0:${PORT_NUM}" --workers "${WEB_CONCURRENCY:-1}" --threads "${GUNICORN_THREADS:-4}" --timeout 90
