# SPDX-License-Identifier: AGPL-3.0-or-later
"""Cancellation for the single active task of a LoRA or Ollama manager."""

import threading


class TaskStop:
    def __init__(self, lock):
        self.lock = lock
        self.requested = None
        self.process = None

    def request(self, task, task_id):
        # The manager holds its lock while reading current and calling us.
        if not task or task.id != task_id or task.status not in ("running", "queued"):
            raise ValueError("任務已結束或識別碼不符")
        if task.phase == "creating":
            raise ValueError("Ollama 已開始建立模型")
        if self.requested != task_id:
            self.requested = task_id
            if self.process:
                self._terminate(self.process)

    def _terminate(self, process):
        if process.poll() is None:
            process.terminate()

            def escalate():
                with self.lock:
                    if self.process is process and process.poll() is None:
                        process.kill()

            timer = threading.Timer(8, escalate)
            timer.daemon = True
            timer.start()

    def check(self, task):
        if self.requested == task.id:
            raise InterruptedError("任務已取消")

    def wait(self, task, process, log):
        # The request can race Popen. Always reap the child before reporting cancellation.
        with self.lock:
            self.process = process
            if self.requested == task.id:
                self._terminate(process)
        try:
            for line in process.stdout:
                log(line)
        finally:
            process.wait()
            with self.lock:
                self.process = None
        self.check(task)
        return process.returncode
