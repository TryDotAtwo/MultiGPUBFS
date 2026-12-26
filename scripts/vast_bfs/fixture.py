"""An ephemeral SSH server on a hosted Linux runner, without Vast credentials."""
import getpass
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import time

from transport import Remote


def run(stage):
    with tempfile.TemporaryDirectory(dir=Path.home()) as tmp:
        here = Path(tmp)
        for key in ("client", "host"):
            subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(here / key)], check=True)
        with socket.socket() as assigned:
            assigned.bind(("127.0.0.1", 0))
            port = assigned.getsockname()[1]
        subprocess.run(["sudo", "mkdir", "-p", "/run/sshd"], check=True)
        log = here / "ssh.log"
        log.touch(mode=0o600)
        subprocess.run(["sudo", "/usr/sbin/sshd", "-f", "/dev/null", "-h", str(here / "host"), "-E", str(log),
                        "-p", str(port), "-o", "ListenAddress=127.0.0.1", "-o", "PasswordAuthentication=no",
                        "-o", "UsePAM=yes", "-o", "AuthenticationMethods=publickey",
                        "-o", f"AuthorizedKeysFile={here}/client.pub", "-o", f"PidFile={here}/pid",
                        "-o", "AllowUsers=" + getpass.getuser()], check=True)
        try:
            client = Remote(getpass.getuser(), ("127.0.0.1", port), here / "client")
            end = time.time() + 450
            if not client.ready(end):
                raise RuntimeError("test ssh did not authenticate")
            for mode in ("fail", "cpu"):
                label = "mgbfs-fixture-" + secrets.token_hex(10)
                output = here / (mode + ".tgz")
                try:
                    client.execute(stage, output, label, "fixture", end + 30, end, mode)
                    if mode == "fail":
                        raise AssertionError("failure lost by SSH")
                except RuntimeError as error:
                    if mode != "fail" or "remote exit" not in str(error):
                        raise
                finally:
                    shutil.rmtree(Path("/tmp") / label, ignore_errors=True)
                with tarfile.open(output) as archive:
                    status = json.load(archive.extractfile("status.json"))
                    assert status == {"phase": "start" if mode == "fail" else "finished", "mode": mode}
                    if mode == "cpu":
                        meta = json.load(archive.extractfile("source.json"))
                        assert meta["after"] == os.environ["AFTER_SHA"]
                        print("INSTALLED_BOTH_WHEELS", meta["new_cli_sha256"])
        except Exception:
            print(log.read_text()[-800:])
            raise
        finally:
            subprocess.run(["sudo", "kill", "-TERM", str(int((here / "pid").read_text()))], check=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
