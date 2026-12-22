"""One outstanding request per private Hermes subprocess pipe."""
import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import BinaryIO

from trajectory_pipeline.executor.archive import scan_credentials


def _encode(value):
    data = json.dumps(value, ensure_ascii=False, allow_nan=False)
    if scan_credentials(data):
        raise ValueError("Unsafe Hermes exchange")
    return (data + "\n").encode()


class WorkerChannel:
    def __init__(self, uid: str, reader: BinaryIO, writer: BinaryIO) -> None:
        self.uid = uid
        self.reader = reader
        self.writer = writer

    def request(self, call_id: str, name: str, payload: dict) -> dict:
        key = [self.uid, call_id, name]
        self.writer.write(_encode([key, payload]))
        self.writer.flush()
        reply, value = json.loads(self.reader.readline())
        if reply != key or not isinstance(value, dict):
            raise ValueError("Unexpected controller response")
        return value


async def serve_worker(proc: asyncio.subprocess.Process, job: dict,
                       handle: Callable[[str, str, dict], Awaitable[dict]]) -> None:
    seen = set()
    proc.stdin.write(_encode(job))
    await proc.stdin.drain()
    while line := await proc.stdout.readline():
        key, data = json.loads(line)
        uid, call, name = key
        if (uid != job["trajectory_id"] or not call or call in seen
                or name not in ("recommend_candidates", "report_site_result")
                or not isinstance(data, dict)):
            raise ValueError("Invalid or repeated controller request")
        seen.add(call)
        result = await handle(call, name, data)
        proc.stdin.write(_encode([key, result]))
        await proc.stdin.drain()
    await proc.wait()
