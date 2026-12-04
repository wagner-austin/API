# The fixture service tools/maketools' deploy case runs through the real
# compose_up and compose_down (tests/test_service_entry.py, MCPs board task
# e990a28b). The services API deploys, Model-Trainer and covenant-radar-api,
# each reserve an NVIDIA GPU, which a node's rootless daemon has no runtime
# for, so the case deploys this instead: an image that builds, an entry that
# starts only when the run's env file reached it, and a port the compose
# file's own healthcheck reads.
FROM busybox:1.36

RUN mkdir -p /srv && echo ok > /srv/index.html

EXPOSE 8000

# The entry refuses to serve without the variable the case writes to the
# run's env file, so a healthy container also proves compose delivered it.
CMD ["sh", "-c", "test -n \"$DEPLOY_FIXTURE_TOKEN\" && exec httpd -f -p 8000 -h /srv"]
