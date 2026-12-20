"""Serial driver for the Arduino + TB6600 + NEMA17 turntable.

Line protocol (115200 baud, '\n' terminated) - see firmware/turntable/turntable.ino
    PING              -> PONG
    SPEED <sps>       -> OK SPEED <sps>
    ACCEL <sps2>      -> OK ACCEL <sps2>
    EN <0|1>          -> OK EN <0|1>
    MOVE <steps>      -> OK MOVE <steps>   ...later...  DONE <absolute_pos>
    POS               -> POS <absolute_pos>
    ZERO              -> OK ZERO
    STOP              -> OK STOP  ...later...  DONE <pos>

Positions are always commanded as ABSOLUTE targets computed from the view index,
target_i = round(i * steps_per_plate_rev / N), so rounding never accumulates and
after N views the plate is exactly back at 0.
"""
from __future__ import annotations

import time

try:
    import serial
    from serial.tools import list_ports
except ImportError:  # allow offline processing without pyserial
    serial = None
    list_ports = None


class TurntableError(RuntimeError):
    pass


def _auto_port() -> str:
    if list_ports is None:
        raise TurntableError("pyserial not installed: pip install pyserial")
    candidates = []
    for p in list_ports.comports():
        desc = f"{p.description} {p.manufacturer or ''} {p.hwid}".lower()
        score = sum(k in desc for k in ("arduino", "ch340", "wch", "usb serial", "acm", "2341"))
        candidates.append((score, p.device))
    if not candidates:
        raise TurntableError("no serial ports found - is the Arduino plugged in?")
    candidates.sort(reverse=True)
    return candidates[0][1]


class Turntable:
    def __init__(self, tt_cfg):
        self.cfg = tt_cfg
        self.steps_per_rev = int(round(
            tt_cfg["motor_full_steps_per_rev"] * tt_cfg["microsteps"] * tt_cfg.get("gear_ratio", 1.0)))
        self.ser = None
        self.position = 0                       # micro-steps, absolute, since ZERO

    # ------------------------------------------------------------- connection
    def __enter__(self) -> "Turntable":
        self.connect()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def connect(self) -> None:
        if serial is None:
            raise TurntableError("pyserial not installed: pip install pyserial")
        port = self.cfg.get("port", "auto")
        port = _auto_port() if port in (None, "", "auto") else port
        print(f"  turntable: opening {port} @ {self.cfg['baud']}")
        self.ser = serial.Serial(port, self.cfg["baud"], timeout=0.1)
        # Opening the port resets an Uno; wait for the firmware banner.
        self._wait_for(lambda l: l.startswith("READY"), timeout=6.0, allow_timeout=True)
        self.ser.reset_input_buffer()
        self._cmd("PING", expect="PONG")
        self._cmd(f"SPEED {int(self.cfg['max_speed_sps'])}", expect="OK SPEED")
        self._cmd(f"ACCEL {int(self.cfg['accel_sps2'])}", expect="OK ACCEL")
        self._cmd("EN 1", expect="OK EN")
        self._cmd("ZERO", expect="OK ZERO")
        self.position = 0
        print(f"  turntable: ready, {self.steps_per_rev} micro-steps per plate revolution")

    def close(self) -> None:
        if self.ser is None:
            return
        try:
            if self.cfg.get("disable_when_idle", False):
                self._cmd("EN 0", expect="OK EN")
        except TurntableError:
            pass
        self.ser.close()
        self.ser = None

    # ------------------------------------------------------------- low level
    def _readline(self) -> str:
        raw = self.ser.readline()
        return raw.decode("ascii", errors="replace").strip() if raw else ""

    on_wait = None                  # callable, pumped while waiting (keeps a preview window live)

    def _pump(self):
        if self.on_wait is not None:
            try:
                self.on_wait()
            except Exception:  # noqa: BLE001  (a preview problem must never stop the motor)
                pass

    def _sleep(self, seconds: float) -> None:
        """Settle time that keeps the preview live."""
        end = time.monotonic() + max(0.0, seconds)
        while time.monotonic() < end:
            self._pump()
            time.sleep(min(0.03, max(0.0, end - time.monotonic())))

    def _wait_for(self, predicate, timeout: float, allow_timeout: bool = False) -> str:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self._pump()
            line = self._readline()
            if not line:
                continue
            if line.startswith("ERR"):
                raise TurntableError(f"firmware error: {line}")
            if predicate(line):
                return line
        if allow_timeout:
            return ""
        raise TurntableError("timeout waiting for turntable reply")

    def _cmd(self, text: str, expect: str, timeout: float = 2.0) -> str:
        self.ser.write((text + "\n").encode("ascii"))
        self.ser.flush()
        return self._wait_for(lambda l: l.startswith(expect), timeout)

    # ------------------------------------------------------------- motion
    def move_steps(self, steps: int) -> None:
        if steps == 0:
            return
        self._cmd(f"MOVE {int(steps)}", expect="OK MOVE")
        line = self._wait_for(lambda l: l.startswith("DONE"), self.cfg.get("move_timeout_s", 60))
        try:
            self.position = int(line.split()[1])
        except (IndexError, ValueError):
            self.position += steps

    def goto_view(self, index: int, n_views: int) -> int:
        """Move to the absolute position of view `index` of `n_views`. Returns steps moved."""
        target = int(round(index * self.steps_per_rev / n_views))
        delta = target - self.position
        self.move_steps(delta)
        self._sleep(self.cfg.get("settle_time_s", 0.5))
        return delta

    def finish_revolution(self) -> None:
        """Continue forward to the next full revolution, then re-zero."""
        rest = (-self.position) % self.steps_per_rev
        self.move_steps(rest)
        self._cmd("ZERO", expect="OK ZERO")
        self.position = 0

    def angle_of_position(self, pos: int | None = None) -> float:
        pos = self.position if pos is None else pos
        return 360.0 * pos / self.steps_per_rev

    def goto_angle(self, angle_deg: float) -> None:
        target = int(round(angle_deg / 360.0 * self.steps_per_rev))
        self.move_steps(target - self.position)
        self._sleep(self.cfg.get("settle_time_s", 0.5))
