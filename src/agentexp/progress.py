"""Optional CLI progress; never changes execution limits or experiment records."""
import asyncio
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
import sys
import time

_enabled = ContextVar('agentexp_progress', default=False)


@contextmanager
def progress_output(enabled=True):
    token = _enabled.set(enabled)
    try:
        yield
    finally:
        _enabled.reset(token)


def progress(message):
    if _enabled.get():
        # No prompts, tool arguments/results, or credentials go to this stream.
        message = ''.join(c if c.isprintable() else ' ' for c in str(message))
        try:
            print(f'[{time.strftime("%H:%M:%S")}] {message}', file=sys.stderr, flush=True)
        except OSError:
            pass  # A closed progress pipe must not fail an experiment.


@asynccontextmanager
async def activity(label):
    if not _enabled.get():
        yield
        return
    started = time.monotonic()
    progress(f'{label}: started')

    async def heartbeat():
        while True:
            await asyncio.sleep(10)
            progress(f'{label}: waiting {time.monotonic() - started:.0f}s')

    ticker = asyncio.create_task(heartbeat())
    status = 'finished'
    try:
        yield
    except BaseException:
        status = 'interrupted/error'
        raise
    finally:
        ticker.cancel()
        await asyncio.gather(ticker, return_exceptions=True)
        progress(f'{label}: {status} ({time.monotonic() - started:.1f}s)')
