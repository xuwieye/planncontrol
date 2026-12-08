import json
import socket
import threading
import unittest

import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'stage'))
from cleanbot_hardware.program_catalog import ProgramCatalogError, query_program_catalog


class CatalogServer:
    """A loopback JSON controller; never opens a real robot connection."""

    def __init__(self, respond):
        self.respond = respond
        self.requests = []
        self.error = None
        self.socket = socket.socket()
        self.socket.bind(("127.0.0.1", 0))
        self.port = self.socket.getsockname()[1]
        self.socket.listen(1)
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        try:
            with self.socket:
                with self.socket.accept()[0] as connection:
                    connection.settimeout(3)
                    with connection.makefile("rb") as stream:
                        while line := stream.readline():
                            request = json.loads(line)
                            self.requests.append(request)
                            payload = (json.dumps(self.respond(request)) + "\r\n").encode()
                            # Ensure responses span multiple TCP writes.
                            for offset in range(0, len(payload), 173):
                                connection.sendall(payload[offset:offset + 173])
        except Exception as exc:
            self.error = exc

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_args):
        self.thread.join(4)
        if self.thread.is_alive():
            raise AssertionError("Fake controller did not stop")
        if self.error is not None:
            raise self.error


class ProgramCatalogTest(unittest.TestCase):
    def test_large_catalog_long_names_and_fragmented_responses(self):
        entries = [
            {
                "id": i,
                "trajectory_name": f"{i}_CB_6c2716ab54217a0715_24_45.txt.txt",
                "creat_time": "2020-02-07 20:15:03",
                "update_time": "2020-02-07 20:15:03",
                "size": 76522,
                "speed": 60,
            }
            for i in range(1, 101)
        ]
        self.assertGreater(len(json.dumps(entries)), 10000)

        def respond(request):
            start = (request["page_num"] - 1) * request["page_size"]
            return {
                "command": "get_program_trajectory_list",
                "page_num": request["page_num"],
                "total_size": len(entries),
                "list": entries[start:start + request["page_size"]],
            }

        with CatalogServer(respond) as server:
            result = query_program_catalog("127.0.0.1", server.port)
        self.assertEqual(result, entries)
        self.assertEqual(len(server.requests), 10)
        self.assertTrue(all(r["command"] == "get_program_trajectory_list" for r in server.requests))
        self.assertTrue(all(r["page_size"] == 10 for r in server.requests))

    def test_repeated_page_fails_instead_of_assuming_occupied_ids_are_free(self):
        def respond(_request):
            return {
                "command": "get_program_trajectory_list",
                "total_size": 2,
                "list": [{"id": 1, "trajectory_name": "user.txt"}],
            }

        with CatalogServer(respond) as server:
            with self.assertRaisesRegex(ProgramCatalogError, "重复"):
                query_program_catalog("127.0.0.1", server.port)

    def test_premature_empty_page_fails_closed(self):
        with CatalogServer(lambda _r: {
            "command": "get_program_trajectory_list", "total_size": 2, "list": []
        }) as server:
            with self.assertRaisesRegex(ProgramCatalogError, "不完整"):
                query_program_catalog("127.0.0.1", server.port)

    def test_short_page_without_total_continues_until_empty(self):
        def respond(request):
            page = request["page_num"]
            return {
                "command": "get_program_trajectory_list",
                "list": [{"id": page, "trajectory_name": f"user_{page}.txt"}] if page < 3 else [],
            }

        with CatalogServer(respond) as server:
            result = query_program_catalog("127.0.0.1", server.port)
        self.assertEqual([p["id"] for p in result], [1, 2])
        self.assertEqual(len(server.requests), 3)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]],verbosity=2)
