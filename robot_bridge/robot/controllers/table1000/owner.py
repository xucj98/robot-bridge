"""Run WebSocket requests on the process's Kit-owning main thread."""

from concurrent.futures import Future
from queue import Empty, Queue
from threading import Lock, Thread


class OwnerThread:
    def __init__(self):
        self.requests = Queue()
        self.lock = Lock()
        self.closing = False

    def call(self, handler, request):
        result = Future()
        with self.lock:
            if self.closing:
                return {"status": "error", "message": "Simulation is shutting down"}
            self.requests.put((handler, request, result))
        return result.result()

    def serve(self, serve, stop):
        server_result = Future()

        def run_server():
            try:
                server_result.set_result(serve())
            except BaseException as error:
                server_result.set_exception(error)

        server = Thread(target=run_server, name="robot-websocket")
        server.start()
        try:
            while not server_result.done():
                try:
                    handler, request, result = self.requests.get(timeout=0.1)
                except Empty:
                    continue
                try:
                    result.set_result(handler(request))
                except BaseException as error:
                    result.set_exception(error)
                    raise
            server_result.result()
        finally:
            with self.lock:
                self.closing = True
                while not self.requests.empty():
                    _, _, result = self.requests.get_nowait()
                    result.set_result({"status": "error", "message": "Simulation is shutting down"})
            stop()
            server.join()
