#!/usr/bin/env python3
"""DHS section 18.2 drills for `h3 --serve`: crash (kill -9) and quota.

Runs against a daemon this script starts itself, on a private port and private
output / media roots. Each drill prints ok / FAIL lines like h3d_smoke.py and
the script exits non-zero if any check fails.

  crash  kill -9 the daemon while a fox-s2-sized job is running, restart it,
         and check that (a) the lost job is reported as JOB_LOST_AFTER_RESTART,
         (b) a new job still renders the CLI md5, (c) the queue is usable.
  quota  start with a 1 MB output quota, render two jobs, and check the design
         rule (DESIGN_DHS.md 15): the oldest job directory is deleted and the
         running job is never touched.

Usage:
  H3_MODEL=/path/to/MiniMax-H3 tools/serve_drills.py [--drill crash|quota|all]
        [--fox-md5 MD5] [--port 8599] [--work /tmp/h3-serve-drills]
"""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import h3d_smoke as S  # noqa: E402  (request helpers, job_body, md5)

failures = []


def check(name, condition, detail=""):
    S.check(name, condition, detail)
    if not condition:
        failures.append(name)


class Daemon:
    def __init__(self, model, port, work, quota_bytes=None):
        self.model = model
        self.url = f"http://127.0.0.1:{port}"
        self.port = port
        self.work = work
        self.quota = quota_bytes
        self.proc = None

    def start(self):
        out = os.path.join(self.work, "out")
        media = os.path.join(self.work, "media")
        logd = os.path.join(self.work, "log")
        for d in (out, media, logd):
            os.makedirs(d, exist_ok=True)
        env = dict(os.environ, H3D_PORT=str(self.port), H3D_OUTPUT_ROOT=out,
                   H3D_MEDIA_ROOT=media, H3D_LOG_DIR=logd)
        if self.quota is not None:
            env["H3D_QUOTA_BYTES"] = str(self.quota)
        log = open(os.path.join(self.work, "daemon.log"), "a")
        self.proc = subprocess.Popen(
            [os.path.join(ROOT, "h3"), "-d", self.model, "--serve"],
            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        deadline = time.time() + 600
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError("daemon exited; see daemon.log")
            try:
                _, info, _ = S.request(self.url, "GET", "/v1/info", timeout=5)
                if info and info.get("ready"):
                    return info
            except OSError:
                pass
            time.sleep(1)
        raise TimeoutError("daemon not ready")

    def kill9(self):
        os.kill(self.proc.pid, signal.SIGKILL)
        self.proc.wait()

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()


def wait_status(url, job_id, wanted, timeout=600):
    deadline = time.time() + timeout
    job = None
    while time.time() < deadline:
        status, job, _ = S.request(url, "GET", f"/v1/jobs/{job_id}")
        if status == 200 and job["status"] in wanted:
            return job
        if status == 200 and job["status"] in ("done", "failed", "cancelled", "timeout"):
            return job
        time.sleep(1)
    return job


def crash_drill(args):
    print("=== crash drill ===")
    work = os.path.join(args.work, "crash")
    shutil.rmtree(work, ignore_errors=True)
    d = Daemon(args.model, args.port, work)
    d.start()
    try:
        # Long enough to be mid-denoise when the kill lands (fox-fast shape).
        body = S.job_body(quality={"preset": "custom", "steps": 20, "layers": 45,
                                   "reuse": 2}, duration={"frames": 22})
        status, data = S.submit(d.url, body)
        check("crash: submit in-flight job", status == 202, data)
        job_id = data["job_id"]
        job = wait_status(d.url, job_id, ("running",), timeout=900)
        check("crash: job reached running before kill", job and job["status"] == "running",
              job and job.get("status"))
        time.sleep(20)
        d.kill9()
        print("killed daemon with SIGKILL")

        d.start()
        status, job, _ = S.request(d.url, "GET", f"/v1/jobs/{job_id}")
        code = (job or {}).get("error", {}).get("code") if isinstance(job, dict) else None
        check("crash: lost job is 404 after restart", status == 404, status)
        check("crash: error code JOB_LOST_AFTER_RESTART",
              code == "JOB_LOST_AFTER_RESTART" or (isinstance(job, dict) and
              "JOB_LOST_AFTER_RESTART" in json.dumps(job)), job)

        status, data = S.submit(d.url, S.job_body())
        check("crash: new job accepted after restart", status == 202, data)
        if status == 202:
            job = wait_status(d.url, data["job_id"], ("done",), timeout=900)
            check("crash: new job done", job and job["status"] == "done",
                  job and job.get("error"))
            if args.fox_md5 and job and job["status"] == "done":
                got = S.md5(job["result"]["mp4_path"])
                check("crash: new job md5 matches the CLI", got == args.fox_md5, got)
    finally:
        d.stop()


def quota_drill(args):
    print("=== quota drill ===")
    work = os.path.join(args.work, "quota")
    shutil.rmtree(work, ignore_errors=True)
    d = Daemon(args.model, args.port, work, quota_bytes=1_000_000)
    info = d.start()
    try:
        check("quota: /v1/info reports the 1 MB limit",
              info.get("quota", {}).get("limit_bytes") == 1_000_000, info.get("quota"))
        status, first = S.submit(d.url, S.job_body())
        job1 = wait_status(d.url, first["job_id"], ("done",))
        check("quota: first job done", job1 and job1["status"] == "done")
        mp4_1 = job1["result"]["mp4_path"] if job1 and job1.get("result") else None

        status, second = S.submit(d.url, S.job_body(seed=7))
        check("quota: second job accepted", status == 202, second)
        job2 = wait_status(d.url, second["job_id"], ("done",))
        check("quota: second job done", job2 and job2["status"] == "done")

        _, info2, _ = S.request(d.url, "GET", "/v1/info")
        used = info2.get("quota", {}).get("used_bytes", 0)
        check("quota: used_bytes reflects the outputs (>0)", used > 0, used)
        check("quota: usage is back under the limit after cleanup",
              used <= 1_000_000 * 0.9, used)
        check("quota: oldest job's mp4 deleted",
              mp4_1 is not None and not os.path.exists(mp4_1), mp4_1)
        check("quota: running or newest job's mp4 kept",
              job2 and os.path.exists(job2["result"]["mp4_path"]))
    finally:
        d.stop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drill", default="all", choices=["crash", "quota", "all"])
    ap.add_argument("--fox-md5", default=os.environ.get("H3_FOX_MD5", ""))
    ap.add_argument("--port", type=int, default=8599)
    ap.add_argument("--work", default="/tmp/h3-serve-drills")
    args = ap.parse_args()
    args.model = os.environ.get("H3_MODEL", "/home/amd/HF-MODELS/MiniMax-H3")
    os.makedirs(args.work, exist_ok=True)
    if args.drill in ("crash", "all"):
        crash_drill(args)
    if args.drill in ("quota", "all"):
        quota_drill(args)
    print(f"{len(failures)} failure(s)")
    for f in failures:
        print("  FAILED:", f)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
