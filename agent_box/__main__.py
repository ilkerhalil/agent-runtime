import os
import signal
import sys
import threading


def main() -> None:
    # Before the slow imports: as PID 1, a SIGTERM without a handler would simply be lost.
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    sys.dont_write_bytecode = True

    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    from . import env
    from .content import Refs
    from .run import run

    box = env.load()
    provider = TracerProvider(resource=Resource.create({"service.name": "agent-box"}))
    refs = Refs()
    provider.add_span_processor(refs)
    exporter = refs.exporter(OTLPSpanExporter(timeout=5))
    provider.add_span_processor(BatchSpanProcessor(exporter))
    delivered = run(box, provider.get_tracer("agent_box"), stop)
    provider.shutdown()
    sys.stdout.flush()
    sys.stderr.flush()
    # Not sys.exit: an abandoned call in another thread must not keep the box alive.
    os._exit(0 if delivered else 1)


main()
