"""Cronómetro do treino: tempo decorrido, velocidade, tempo restante e hora prevista de fim."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta


def fmt_duration(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "--:--"
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


EPOCH_RE = re.compile(r"^\s*epoch (\d+)/(\d+)\s*$", re.IGNORECASE)


@dataclass
class TrainingMonitor:
    total_epochs: int | None = None
    started: float = field(default_factory=time.monotonic)
    first_step_at: float | None = None
    first_step: int = 0
    step: int = 0
    total: int = 0
    loss: float | None = None
    exact_epoch: int | None = None   # lida da linha "epoch X/Y" do sd-scripts

    def read_line(self, line: str) -> None:
        m = EPOCH_RE.search(line)
        if m:
            self.exact_epoch, self.total_epochs = int(m.group(1)), int(m.group(2))

    def update(self, step: int, total: int, loss: float | None = None, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        if self.first_step_at is None and step > 0:
            # a velocidade conta a partir do 1.º passo (antes disso é a cache de latentes)
            self.first_step_at, self.first_step = now, step
        self.step, self.total = step, total
        if loss is not None:
            self.loss = loss

    def elapsed(self, now: float | None = None) -> float:
        return (time.monotonic() if now is None else now) - self.started

    def sec_per_step(self, now: float | None = None) -> float | None:
        if self.first_step_at is None:
            return None
        now = time.monotonic() if now is None else now
        done = self.step - self.first_step
        if done <= 0:
            return None
        return (now - self.first_step_at) / done

    def remaining(self, now: float | None = None) -> float | None:
        sps = self.sec_per_step(now)
        if sps is None or not self.total:
            return None
        return sps * max(self.total - self.step, 0)

    def epoch(self) -> int | None:
        if self.exact_epoch:
            return self.exact_epoch
        if not self.total_epochs or not self.total:
            return None
        per = self.total / self.total_epochs
        return min(self.total_epochs, int(self.step // per) + 1)

    def text(self, now: float | None = None, wall: datetime | None = None) -> str:
        el = fmt_duration(self.elapsed(now))
        if not self.total:
            return f"⏱ Decorrido {el} · a preparar (cache de latentes e do text encoder)…"
        rem = self.remaining(now)
        pct = self.step / max(self.total, 1)
        bar = "█" * int(pct * 20) + "░" * (20 - int(pct * 20))
        lines = [f"{bar} {pct:.0%} · passo {self.step}/{self.total}"
                 + (f" · época {self.epoch()}/{self.total_epochs}" if self.epoch() else "")]
        line2 = f"⏱ Decorrido {el} · ⏳ Restante {fmt_duration(rem) if rem is not None else 'a calcular…'}"
        if rem is not None:
            end = (wall or datetime.now()) + timedelta(seconds=rem)
            line2 += f" · 🏁 Fim previsto {end:%H:%M}"
        lines.append(line2)
        sps = self.sec_per_step(now)
        extra = []
        if sps:
            extra.append(f"{sps:.2f} s/passo")
        if self.loss is not None:
            extra.append(f"loss {self.loss:.4f}")
        if extra:
            lines.append(" · ".join(extra))
        return "\n".join(lines)
