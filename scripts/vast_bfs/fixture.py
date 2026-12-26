"""An ephemeral SSH server on a hosted Linux runner, without Vast credentials."""
import getpass
import io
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

from provider import API, GITHUB
from transport import START, LostSSH, Remote, signed_input


class DisconnectAfterStart(Remote):
    dropped = False
    resumed = False

    def call(self, command, end, **options):
        answer = super().call(command, end, **options)
        if START in command and "cpu" in command:
            if not self.dropped:
                self.dropped = True
                raise LostSSH("simulate an interrupted acknowledgement after launch")
            self.resumed = answer.strip()==b"RESUMED"
        return answer


def exercise_result_reader(stage, here):
    # Use this run's bound parameters. Worker setup alone cannot exercise
    # the finished GPU report branch that rejected a non-default input.
    from transport import write_evidence
    from worker import BOTH, PRESETS
    binding = json.loads((stage / "binding.json").read_text())
    kind = binding["workload"]
    presets = ("maxmemory",) if kind == "paths" else PRESETS
    stem = "path" if kind == "paths" else "permutation"
    if kind == "unitriangular":
        stem = "ut-" + "-".join(map(str, binding["case"]))
    records = {"status.json": {"mode": "gpu", "phase": "finished"}, "comparison.json": {}}
    for name in BOTH:
        for preset in presets:
            records["comparison.json"][f"{name}-{preset}"] = {}
            records[f"{name}/{stem}-{preset}.json"] = {}
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w:gz") as archive:
        for name, value in records.items():
            entry = tarfile.TarInfo(name)
            data = json.dumps(value).encode()
            entry.size = len(data)
            archive.addfile(entry, io.BytesIO(data))
    write_evidence(payload.getvalue(), here / "reader.tgz", "gpu", binding)
    print("BOUND_RESULT_READER_OK", stem)


def run(stage):
    gh = API(GITHUB, os.environ.pop("GH_TOKEN"))
    artifact = int(os.environ["INPUT_ARTIFACT"])
    with tempfile.TemporaryDirectory(dir=Path.home()) as tmp:
        here = Path(tmp)
        exercise_result_reader(stage, here)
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
            client = DisconnectAfterStart(getpass.getuser(), ("127.0.0.1", port), here / "client")
            end = time.time() + 450
            if not client.ready(end):
                raise RuntimeError("test ssh did not authenticate")
            for mode in ("fail", "cpu"):
                label = "mgbfs-fixture-" + secrets.token_hex(10)
                output = here / (mode + ".tgz")
                try:
                    client.execute(stage, output, label, "fixture", end + 30, end, mode,
                                   download=lambda deadline: signed_input(gh, artifact, deadline))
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
                        assert client.dropped and client.resumed
                        print("EXISTING_WORKER_REATTACHED")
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
