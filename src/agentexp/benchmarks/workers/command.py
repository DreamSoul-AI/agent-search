"""Linux command supervisor, copied into the task container by the worker.

No project imports: task images only need Python 3's standard library. The
deadline belongs to the container process group, not the host Docker client.
"""
import codecs
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

KILL_GRACE_SECONDS = 2


def live_group(group):
    for path in Path('/proc').glob('[0-9]*/stat'):
        try:
            fields = path.read_text().rsplit(')', 1)[1].split()
            if int(fields[2]) == group and fields[0] not in ('Z', 'X'):
                return True
        except FileNotFoundError:
            pass  # A process exited while /proc was being read.
    return False


def signal_group(group, sig):
    try:
        os.killpg(group, sig)
    except ProcessLookupError:
        pass


class Output:
    def __init__(self, pipe, limit):
        self.text = ''
        self.truncated = False
        self.error = None
        self.thread = threading.Thread(target=self.read, args=(pipe, limit), daemon=True)
        self.thread.start()

    def read(self, pipe, limit):
        decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
        try:
            with pipe:
                while True:
                    chunk = os.read(pipe.fileno(), 65536)
                    text = decoder.decode(chunk, final=not chunk)
                    remaining = limit - len(self.text)
                    self.text += text[:remaining]
                    self.truncated |= len(text) > remaining
                    if not chunk:
                        break
        except Exception as exc:
            self.error = exc


def execute(command, timeout_seconds, max_output_chars):
    started = time.monotonic()
    process = subprocess.Popen(['bash', '-c', command], start_new_session=True,
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    outputs = [Output(process.stdout, max_output_chars), Output(process.stderr, max_output_chars)]
    timed_out = False
    completed = False
    try:
        try:
            process.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
        # A shell can exit before children close its output pipes. Include that
        # wait in the same deadline; never start another full timeout here.
        if not timed_out:
            for output in outputs:
                output.thread.join(timeout=max(0, started + timeout_seconds - time.monotonic()))
            timed_out = any(output.thread.is_alive() for output in outputs)
        if timed_out:
            signal_group(process.pid, signal.SIGTERM)
            deadline = time.monotonic() + KILL_GRACE_SECONDS
            while live_group(process.pid) and time.monotonic() < deadline:
                time.sleep(.05)
            signal_group(process.pid, signal.SIGKILL)
        process.wait(timeout=KILL_GRACE_SECONDS)
        deadline = time.monotonic() + KILL_GRACE_SECONDS
        while timed_out and live_group(process.pid) and time.monotonic() < deadline:
            time.sleep(.05)
        if timed_out and live_group(process.pid):
            raise RuntimeError('Command process group could not be stopped')
        for output in outputs:
            output.thread.join(timeout=KILL_GRACE_SECONDS)
            if output.thread.is_alive() or output.error:
                raise RuntimeError('Command output could not be closed after process cleanup')
        completed = True
        return dict(stdout=outputs[0].text, stderr=outputs[1].text,
                    truncated=any(o.truncated for o in outputs),
                    return_code=124 if timed_out else process.returncode,
                    timed_out=timed_out, timeout_seconds=timeout_seconds,
                    elapsed_seconds=round(time.monotonic() - started, 3))
    finally:
        if not completed:
            signal_group(process.pid, signal.SIGKILL)
        # Successful, explicitly redirected background services retain normal
        # shell semantics. Pier owns their eventual container cleanup.


if __name__ == '__main__':
    if sys.argv[1:] == ['--check']:
        assert Path('/proc/self/stat').is_file(), 'Linux /proc is required'
        print('agentexp-command-v1')
    else:
        print(json.dumps(execute(**json.loads(sys.argv[1])), ensure_ascii=True))
