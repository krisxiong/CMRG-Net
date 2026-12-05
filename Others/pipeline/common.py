"""公共工具：命令执行、日志、断点标记、并发。"""

from __future__ import annotations

import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Iterable, Sequence

from config import LOG_DIR, MARKER_DIR, OTHERS, OTHERS_CWD, PROJECT_ROOT, WORK1, WORK1_CWD


def ensure_dirs() -> None:
    for path in (LOG_DIR, MARKER_DIR, OTHERS / "runs" / "metrics"):
        path.mkdir(parents=True, exist_ok=True)


def log(message: str, log_file: Path | None = None) -> None:
    line = f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} {message}"
    print(line, flush=True)
    if log_file is not None:
        with log_file.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def marker_path(step: str) -> Path:
    safe = step.replace("/", "_").replace("\\", "_").replace(":", "_").replace(" ", "_")
    return MARKER_DIR / f"{safe}.done"


def is_done(step: str) -> bool:
    return marker_path(step).exists()


def set_done(step: str) -> None:
    marker_path(step).write_text(datetime.now().isoformat(), encoding="utf-8")


def run(
    command: Sequence[str],
    step: str,
    *,
    cwd: Path = PROJECT_ROOT,
    force: bool = False,
    log_name: str | None = None,
) -> None:
    """执行一条命令；已完成的 step 自动跳过。失败立即抛出，便于定位。"""

    if not force and is_done(step):
        print(f"[skip] {step} (done)", flush=True)
        return

    log_file = LOG_DIR / f"{log_name or step.replace(':', '_')}.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    log(f"[run ] {step}", log_file)
    log(f"       {' '.join(str(part) for part in command)}", log_file)

    started = time.time()
    process = subprocess.Popen(
        [str(part) for part in command],
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="", flush=True)
        with log_file.open("a", encoding="utf-8") as handle:
            handle.write(line)
    code = process.wait()
    elapsed = (time.time() - started) / 60

    if code != 0:
        log(f"[fail] {step} exit={code} after {elapsed:.1f} min", log_file)
        raise RuntimeError(f"{step} failed with exit code {code}")

    set_done(step)
    log(f"[ok  ] {step} in {elapsed:.1f} min", log_file)


def run_parallel(tasks: Iterable[tuple[str, Sequence[str], Path]], max_workers: int, force: bool = False) -> None:
    """并发执行多个 (step, command, cwd)；任一失败则整体抛错。"""

    pending = [(step, cmd, cwd) for step, cmd, cwd in tasks if force or not is_done(step)]
    if not pending:
        print("[skip] all parallel tasks already done", flush=True)
        return

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(run, cmd, step, cwd=cwd, force=force, log_name=f"par_{step.replace(':', '_')}"): step
            for step, cmd, cwd in pending
        }
        for future in as_completed(futures):
            future.result()


# ------------------------------------------------------------------ 便捷封装
def work1(cmd: Sequence[str]) -> list[str]:
    """work1 目录下的命令（train.py / scripts/*.py）。"""
    return list(cmd)


def others(cmd: Sequence[str]) -> list[str]:
    """Others 目录下的命令。"""
    return list(cmd)


WORK1_CWD = WORK1
OTHERS_CWD = OTHERS
