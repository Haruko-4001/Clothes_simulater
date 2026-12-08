"""Run with gunicorn --config docker/gunicorn.conf.py from the repo root."""

bind = "127.0.0.1:8000"
wsgi_app = "app.serve:create_wsgi_app()"
workers = 1
worker_class = "gthread"
threads = 8
preload_app = False


def post_worker_init(worker):
    worker.wsgi.extensions["tryon_session"].start()


def worker_exit(server, worker):
    app = getattr(worker, "wsgi", None)
    if app is not None:
        app.extensions["tryon_session"].stop()
