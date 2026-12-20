"""Talk to recall-helper over its Unix socket, and start it when needed.

No Sublime imports here, so this module can be tested on its own.
"""

import json
import os
import socket
import stat
import subprocess
import time

DEFAULT_TIMEOUT = 10.0
LOG_MAX_BYTES = 5 * 1024 * 1024


class HelperError(Exception):
    """The helper replied with an error, or could not be reached."""


def default_home():
    """Where the helper keeps its Index, models and socket."""
    home = os.path.expanduser("~")
    if os.uname().sysname == "Darwin":
        return os.path.join(home, "Library", "Application Support", "Recall")
    return os.path.join(home, ".local", "share", "recall")


class Client(object):
    def __init__(self, home):
        self.home = home
        self.socket_path = os.path.join(home, "recall.sock")

    def _connect(self, timeout):
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(timeout)
        try:
            s.connect(self.socket_path)
        except (OSError, socket.error) as e:
            s.close()
            raise HelperError("helper not reachable: {}".format(e))
        return s

    def request(self, payload, timeout=DEFAULT_TIMEOUT):
        """Send one request and return the decoded reply. Raises HelperError."""
        s = self._connect(timeout)
        try:
            s.sendall((json.dumps(payload) + "\n").encode("utf-8"))
            reply = _read_line(s)
        except socket.timeout:
            raise HelperError("helper timed out")
        except (OSError, socket.error) as e:
            raise HelperError("helper connection failed: {}".format(e))
        finally:
            s.close()
        if reply is None:
            raise HelperError("helper closed the connection")
        data = json.loads(reply)
        if not data.get("ok", False):
            raise HelperError(data.get("error", "unknown error"))
        return data

    def stream(self, payload, on_event, timeout=300.0):
        """Send one request and call on_event(dict) for each reply line.

        on_event may return False to stop reading (the helper then stops generating).
        """
        s = self._connect(timeout)
        try:
            s.sendall((json.dumps(payload) + "\n").encode("utf-8"))
            buf = b""
            while True:
                try:
                    chunk = s.recv(65536)
                except socket.timeout:
                    raise HelperError("helper timed out")
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if not line.strip():
                        continue
                    if on_event(json.loads(line.decode("utf-8"))) is False:
                        return
        except (OSError, socket.error) as e:
            raise HelperError("helper connection failed: {}".format(e))
        finally:
            s.close()

    def ping(self, timeout=2.0):
        try:
            self.request({"cmd": "ping"}, timeout=timeout)
            return True
        except HelperError:
            return False
        except ValueError:
            return False


def _read_line(s):
    buf = b""
    while b"\n" not in buf:
        chunk = s.recv(65536)
        if not chunk:
            return buf.decode("utf-8") if buf else None
        buf += chunk
    return buf.split(b"\n", 1)[0].decode("utf-8")


class HelperProcess(object):
    """Starts recall-helper as a detached background process."""

    def __init__(self, binary, home, embedder=None):
        self.binary = binary
        self.home = home
        self.embedder = embedder
        self.client = Client(home)

    def binary_ok(self):
        return os.path.isfile(self.binary)

    def ensure_running(self, wait=8.0):
        """Return True when the helper answers a ping, starting it if needed."""
        if self.client.ping():
            return True
        if not self.binary_ok():
            raise HelperError("helper binary not found at {}".format(self.binary))
        self._make_executable()
        if not os.path.isdir(self.home):
            os.makedirs(self.home)
        args = [self.binary, "serve", "--home", self.home]
        if self.embedder and os.path.isfile(self.embedder):
            args += ["--embedder", self.embedder]
        log_path = os.path.join(self.home, "helper.log")
        try:
            if os.path.getsize(log_path) > LOG_MAX_BYTES:
                os.replace(log_path, log_path + ".1")
        except OSError:
            pass
        log = open(log_path, "ab")
        try:
            subprocess.Popen(
                args,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                close_fds=True,
                start_new_session=True,
                cwd=self.home,
            )
        finally:
            log.close()
        deadline = time.time() + wait
        while time.time() < deadline:
            if self.client.ping(timeout=1.0):
                return True
            time.sleep(0.1)
        raise HelperError("helper did not start; see {}".format(os.path.join(self.home, "helper.log")))

    def stop(self):
        try:
            self.client.request({"cmd": "shutdown"}, timeout=2.0)
        except (HelperError, ValueError):
            pass

    def _make_executable(self):
        mode = os.stat(self.binary).st_mode
        if not mode & stat.S_IXUSR:
            os.chmod(self.binary, mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
