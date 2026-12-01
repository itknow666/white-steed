#!/usr/bin/env python3
"""Thin SSH helper for the AutoDL GPU box.

Subcommands
  ping                       print remote facts
  run <cmd>                  run a remote shell command, stream output
  put <local> <remote>       upload file (sftp, resumable-ish by retry)
  get <remote> <local>       download file
  install-key                append local id_ed25519.pub to remote authorized_keys
  tarup <localdir> <remote>  tar+gzip a local dir and stream it to remote, extract there

Password is read from _agent/.remote_secret.json (never printed).
"""
import io
import json
import os
import posixpath
import socket
import stat
import sys
import tarfile
import time

import paramiko

HERE = os.path.dirname(os.path.abspath(__file__))
SECRET = os.path.join(HERE, ".remote_secret.json")
PUBKEY = os.path.join(os.path.expanduser("~"), ".ssh", "id_ed25519.pub")


def secret():
    with open(SECRET, "r", encoding="utf-8") as fh:
        return json.load(fh)


def connect(cfg, tries=8, use_key=True):
    last = None
    time.sleep(1.0)
    for i in range(tries):
        cli = paramiko.SSHClient()
        cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        try:
            kwargs = dict(
                hostname=cfg["host"],
                port=int(cfg["port"]),
                username=cfg.get("user", "root"),
                timeout=25,
                banner_timeout=40,
                auth_timeout=40,
                allow_agent=False,
                look_for_keys=False,
            )
            if use_key and os.path.exists(PUBKEY):
                kwargs["key_filename"] = PUBKEY[:-4]
            else:
                kwargs["password"] = cfg["password"]
            cli.connect(**kwargs)
            tr = cli.get_transport()
            tr.set_keepalive(20)
            return cli
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(3 + i * 3)
    raise SystemExit("connect failed after %d tries: %r" % (tries, last))


def run(cli, cmd, timeout=600):
    chan = cli.get_transport().open_session()
    chan.settimeout(timeout)
    chan.exec_command(cmd)
    out = []
    while True:
        if chan.recv_ready():
            out.append(chan.recv(65536))
        if chan.recv_stderr_ready():
            out.append(chan.recv_stderr(65536))
        if chan.exit_status_ready() and not chan.recv_ready() and not chan.recv_stderr_ready():
            break
        time.sleep(0.02)
    code = chan.recv_exit_status()
    chan.close()
    return code, b"".join(out).decode("utf-8", "replace")


def sftp_put(cli, local, remote, tries=5):
    size = os.path.getsize(local)
    os.makedirs(os.path.dirname(local) or ".", exist_ok=True)
    for i in range(tries):
        try:
            sf = cli.open_sftp()
            t0 = time.time()
            base = 0
            mode = "wb"
            if i > 0:
                try:
                    base = sf.stat(remote).st_size
                    if base >= size:
                        sf.close()
                        return
                    mode = "ab"
                except IOError:
                    base = 0
            with open(local, "rb") as src, sf.open(remote, mode) as dst:
                src.seek(base)
                dst.set_pipelined(True)
                dst.seek(base)
                while True:
                    buf = src.read(1 << 20)
                    if not buf:
                        break
                    dst.write(buf)
            got = sf.stat(remote).st_size
            sf.close()
            if got == size:
                print("put ok %s -> %s (%d bytes, %.1fs)" % (local, remote, size, time.time() - t0))
                return
            print("put size mismatch %d/%d, retry" % (got, size))
        except Exception as exc:  # noqa: BLE001
            print("put attempt %d failed: %r" % (i + 1, exc))
            time.sleep(3)
    raise SystemExit("put failed: %s" % local)


def sftp_get(cli, remote, local, tries=5):
    for i in range(tries):
        try:
            sf = cli.open_sftp()
            os.makedirs(os.path.dirname(local) or ".", exist_ok=True)
            base = 0
            mode = "wb"
            if i > 0 and os.path.exists(local):
                base = os.path.getsize(local)
                mode = "ab"
            with sf.open(remote, "rb") as src, open(local, mode) as dst:
                src.seek(base)
                while True:
                    buf = src.read(1 << 20)
                    if not buf:
                        break
                    dst.write(buf)
            want = sf.stat(remote).st_size
            sf.close()
            got = os.path.getsize(local)
            if got == want:
                print("get ok %s -> %s (%d bytes)" % (remote, local, got))
                return
            print("get size mismatch %d/%d, retry" % (got, want))
        except Exception as exc:  # noqa: BLE001
            print("get attempt %d failed: %r" % (i + 1, exc))
            time.sleep(3)
    raise SystemExit("get failed: %s" % remote)


def tar_stream(cli, localdir, remote_dir, excludes=()):
    """tar.gz localdir in-process, push over sftp to remote file, extract there."""
    tmp = posixpath.join("/tmp", "upload-%d.tar.gz" % int(time.time()))
    sf = cli.open_sftp()
    with sf.open(tmp, "wb") as dst:
        dst.set_pipelined(True)
        proc = tarfile.open(fileobj=_PipeWriter(dst), mode="w|gz", compresslevel=6)
        root = os.path.abspath(localdir)
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in excludes]
            for name in filenames:
                full = os.path.join(dirpath, name)
                rel = os.path.relpath(full, root)
                proc.add(full, arcname=rel)
        proc.close()
    sf.close()
    code, out = run(cli, "mkdir -p %s && tar -xzf %s -C %s && rm -f %s && du -sh %s"
                    % (remote_dir, tmp, remote_dir, tmp, remote_dir))
    return code, out


class _PipeWriter(io.RawIOBase):
    def __init__(self, fh):
        self.fh = fh

    def write(self, b):
        self.fh.write(b)
        return len(b)

    def writable(self):
        return True


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    cfg = secret()
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    cmd = sys.argv[1]

    if cmd == "install-key":
        cli = connect(cfg, use_key=False)
        key = open(PUBKEY, "r", encoding="utf-8").read().strip()
        script = (
            "mkdir -p ~/.ssh && chmod 700 ~/.ssh && touch ~/.ssh/authorized_keys && "
            "chmod 600 ~/.ssh/authorized_keys && "
            "grep -qF '%s' ~/.ssh/authorized_keys || echo '%s' >> ~/.ssh/authorized_keys; "
            "wc -l < ~/.ssh/authorized_keys" % (key, key)
        )
        print(run(cli, script)[1])
        cli.close()
        return

    cli = connect(cfg)
    try:
        if cmd == "plan":
            # 一个连接里按顺序执行 plan 文件里的多条指令，避免反复重连被代理限流。
            for raw in open(sys.argv[2], "r", encoding="utf-8-sig"):
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                verb, _, rest = line.partition(" ")
                rest = rest.strip()
                print(">>> %s %s" % (verb, rest[:120]), flush=True)
                if verb == "put":
                    local, remote = rest.rsplit(" ", 1)
                    sftp_put(cli, local, remote)
                elif verb == "get":
                    remote, local = rest.rsplit(" ", 1)
                    sftp_get(cli, remote, local)
                elif verb == "run":
                    code, out = run(cli, rest, timeout=int(os.environ.get("REMOTE_TIMEOUT", "1800")))
                    sys.stdout.write(out)
                    sys.stdout.flush()
                    print("[exit %d]" % code, flush=True)
                elif verb == "runfile":
                    sftp_put(cli, rest, "/tmp/_plan_run.sh")
                    code, out = run(cli, "bash /tmp/_plan_run.sh",
                                    timeout=int(os.environ.get("REMOTE_TIMEOUT", "1800")))
                    sys.stdout.write(out)
                    sys.stdout.flush()
                    print("[exit %d]" % code, flush=True)
                else:
                    raise SystemExit("bad plan verb: %s" % verb)
        elif cmd == "ping":
            print(run(cli, sys.argv[2] if len(sys.argv) > 2 else "hostname; whoami; nvidia-smi; df -h /root")[1])
        elif cmd == "run":
            code, out = run(cli, sys.argv[2], timeout=int(os.environ.get("REMOTE_TIMEOUT", "1800")))
            sys.stdout.write(out)
            sys.stdout.flush()
            raise SystemExit(code)
        elif cmd == "put":
            sftp_put(cli, sys.argv[2], sys.argv[3])
        elif cmd == "get":
            sftp_get(cli, sys.argv[2], sys.argv[3])
        elif cmd == "tarup":
            excl = tuple(sys.argv[4].split(",")) if len(sys.argv) > 4 else ()
            print(tar_stream(cli, sys.argv[2], sys.argv[3], excl))
        else:
            raise SystemExit(__doc__)
    finally:
        cli.close()


if __name__ == "__main__":
    main()
