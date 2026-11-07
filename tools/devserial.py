"""A small client for a PicoDeck device's dev-command console over USB serial, for
run_bench.py: commands, a reboot, file transfers and passive listening.

It speaks what PicoDeck's tools/picodeck_mcp.py speaks (that module can't be imported without the
MCP server): a command is a line; replies are `[DEV] ...` lines; getb64 sends `[DEV] B64 size=N`,
`~<base64>` lines and `[DEV] B64_END fnv1a=<hex>`; putb64 answers `Ready B64`, an `ACK n` per
line, and `File received ... fnv1a=<hex>`. Both transfers are checked against the device's
FNV-1a. A native app's log lines have no prefix.

The port is held alone: opened with TIOCEXCL, so no other program can open it meanwhile, and
other_holders() names any program that had it open first. pyserial is imported only to open a
real port (its SerialException is an OSError, which is what the rest catches), so the rest runs
and is tested without it.
"""
import base64
import fcntl
import os
import re
import termios
import time
from pathlib import Path

B64_CHUNK = 512  # base64 characters a putb64 line: 384 bytes, within the device's write buffer


class DeviceError(RuntimeError):
    pass


def fnv1a(data, h=2166136261):
    for b in data:
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    return h


def other_holders(path):
    """[(pid, command line)] of the other processes holding the serial device open (Linux's
    /proc; empty where there is none to read)."""
    try:
        target = os.path.realpath(path)
    except OSError:
        return []
    found = []
    for proc in Path("/proc").glob("[0-9]*"):
        if int(proc.name) == os.getpid():
            continue
        try:
            fds = list((proc / "fd").iterdir())
        except OSError:
            continue
        for fd in fds:
            try:
                if os.readlink(fd) == target:
                    cmd = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
                    found.append((int(proc.name), cmd.strip()))
                    break
            except OSError:
                continue
    return found


class Device:
    """One device's console. `sink`, when set, is called with every line the device sends, except
    a transfer's base64 lines."""

    def __init__(self, path, sink=None):
        self.path = path
        self.sink = sink
        self.ser = None
        self.buf = b""

    # --- the port ---------------------------------------------------------------------------

    def open(self, timeout=10.0):
        """Opens the port, retrying while it is being set up (it reappears after a reboot before
        it can be opened)."""
        try:
            import serial
        except ImportError:
            raise DeviceError("pyserial is not installed: pip install -r tools/requirements.txt") from None
        deadline = time.monotonic() + timeout
        while True:
            try:
                self.ser = serial.Serial(self.path, baudrate=115200, timeout=0.1)
                break
            except OSError as e:
                if time.monotonic() > deadline:
                    raise DeviceError(f"cannot open {self.path}: {e}") from None
                time.sleep(0.1)
        try:
            fcntl.ioctl(self.ser.fileno(), termios.TIOCEXCL)
        except OSError as e:
            self.close()
            raise DeviceError(f"cannot hold {self.path} alone: {e}") from None
        self.buf = b""

    def close(self):
        if self.ser is not None:
            try:
                self.ser.close()
            except OSError:
                pass
        self.ser = None

    def _wait_path(self, present, timeout):
        deadline = time.monotonic() + timeout
        while os.path.exists(self.path) != present:
            if time.monotonic() > deadline:
                return False
            time.sleep(0.05)
        return True

    # --- lines ------------------------------------------------------------------------------

    def send(self, line):
        if self.ser is None:
            raise DeviceError(f"{self.path} is not open")
        try:
            self.ser.write(line.encode() + b"\n")
            self.ser.flush()
        except OSError as e:
            raise DeviceError(f"write to {self.path} failed: {e}") from None

    def readline(self, deadline):
        """The next line, without its line ending; None at the deadline."""
        while b"\n" not in self.buf:
            if time.monotonic() > deadline:
                return None
            if self.ser is None:
                raise DeviceError(f"{self.path} is not open")
            try:
                chunk = self.ser.read(max(1, self.ser.in_waiting))
            except OSError as e:
                raise DeviceError(f"{self.path} went away: {e}") from None
            self.buf += chunk
        raw, self.buf = self.buf.split(b"\n", 1)
        line = raw.rstrip(b"\r").decode("utf-8", errors="replace")
        if self.sink and not line.startswith("~"):
            self.sink(line)
        return line

    def listen(self, match, timeout):
        """Reads, sending nothing, until a line for which match(line) is true; returns it, or
        None after timeout seconds."""
        deadline = time.monotonic() + timeout
        while True:
            line = self.readline(deadline)
            if line is None or match(line):
                return line

    def drain(self, quiet=0.3, limit=5.0):
        """Reads until the device has been quiet for `quiet` seconds (or `limit` passes)."""
        end = time.monotonic() + limit
        while time.monotonic() < end:
            if self.readline(min(end, time.monotonic() + quiet)) is None:
                return

    def command(self, cmd, done, timeout=5.0):
        """Sends a command; returns the first reply line for which done(line) is true, or None
        after timeout seconds."""
        self.send(cmd)
        return self.listen(done, timeout)

    # --- the device -------------------------------------------------------------------------

    def reboot(self, gone_timeout=10.0, back_timeout=30.0):
        """`reboot`, then the port again once the device is back (its boot log follows)."""
        self.send("reboot")
        time.sleep(0.2)
        self.close()
        if not self._wait_path(False, gone_timeout):
            raise DeviceError(f"{self.path} did not go away after `reboot`")
        if not self._wait_path(True, back_timeout):
            raise DeviceError(f"{self.path} did not come back {back_timeout:.0f} s after `reboot`")
        self.open()

    STATUS = re.compile(r"\[DEV\] Status: app=(.*?) app_uptime_ms=")

    def running_app(self, tries=3):
        """The running app's name, or None at the launcher."""
        for _ in range(tries):
            line = self.command("status", lambda l: self.STATUS.search(l) is not None, 3.0)
            if line:
                app = self.STATUS.search(line).group(1)
                return None if app == "launcher" else app
        raise DeviceError("no reply to `status`")

    def wait_launcher(self, timeout=30.0):
        deadline = time.monotonic() + timeout
        while True:
            app = self.running_app()
            if app is None:
                return
            if time.monotonic() > deadline:
                raise DeviceError(f"still running {app} after {timeout:.0f} s, not at the launcher")
            time.sleep(1.0)

    def get_file(self, path, attempts=3):
        """The file's bytes, or None if the device has no such file."""
        for attempt in range(attempts):
            try:
                return self._get_file_once(path)
            except DeviceError as e:
                if attempt == attempts - 1 or "transfer" not in str(e):
                    raise
                self.drain()

    def _get_file_once(self, path):
        self.send(f"getb64 {path}")
        raw, size, bad = bytearray(), None, False
        deadline = time.monotonic() + 10.0
        while True:
            line = self.readline(deadline)
            if line is None:
                raise DeviceError(f"getb64 {path}: transfer stalled after {len(raw)} bytes")
            deadline = time.monotonic() + 10.0
            if line.startswith("~"):
                try:
                    raw += base64.b64decode(line[1:], validate=True)
                except ValueError:
                    bad = True  # read on to the footer, so the next command starts clean
            elif "B64 size=" in line:
                size = int(line.split("size=")[1].split()[0])
                raw.clear()
                bad = False
            elif "Failed to open file" in line:
                return None
            elif "B64_END" in line:
                fnv = int(line.split("fnv1a=")[1].split()[0], 16)
                if bad:
                    raise DeviceError(f"getb64 {path}: corrupted transfer line")
                if size is not None and size >= 0 and len(raw) != size:
                    raise DeviceError(f"getb64 {path}: transfer size {len(raw)}, expected {size}")
                if fnv1a(bytes(raw)) != fnv:
                    raise DeviceError(f"getb64 {path}: transfer failed its fnv1a check")
                return bytes(raw)

    def put_file(self, path, data):
        """Writes data to the device's path (overwriting it), checked by the device's fnv1a."""
        line = self.command(f"putb64 {path} {len(data)}",
                            lambda l: "Ready B64" in l or "Failed to open" in l or "Usage:" in l
                            or "Unknown command" in l, 5.0)
        if line is None or "Ready B64" not in line:
            raise DeviceError(f"putb64 {path}: {line or 'no reply'}")
        b64 = base64.b64encode(data).decode()
        final = None
        for off in range(0, len(b64), B64_CHUNK):
            line = self.command(b64[off:off + B64_CHUNK],
                                lambda l: "ACK " in l or "File received" in l or "Error" in l, 15.0)
            if line is None or "Error" in line:
                raise DeviceError(f"putb64 {path}: {line or 'no ACK'}")
            if "File received" in line:
                final = line
        if final is None:
            final = self.listen(lambda l: "File received" in l or "Error" in l, 15.0)
        if final is None or "File received" not in final:
            raise DeviceError(f"putb64 {path}: {final or 'no File received'}")
        if int(final.split("fnv1a=")[1].split()[0], 16) != fnv1a(data):
            raise DeviceError(f"putb64 {path}: the device wrote different bytes")
