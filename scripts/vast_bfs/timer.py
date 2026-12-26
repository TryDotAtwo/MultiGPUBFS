"""Instance-local backstop. Never use the account credential on a worker."""
import os
from pathlib import Path
import sys
import time
from urllib.request import Request, urlopen


def arm(instance, scoped_key, deadline, *, marker=Path("/tmp/mgbfs-timer"), clock=time.time,
        pause=time.sleep, send=urlopen):
    if not instance.isdecimal() or not scoped_key or deadline <= 0:
        raise ValueError("instance timer identity")
    request = Request(f"https://console.vast.ai/api/v0/instances/{instance}/", method="DELETE",
                      headers={"Authorization": "Bearer " + scoped_key})
    marker.write_text(f"{instance} {deadline} {os.getpid()}\n")
    while clock() < deadline:
        pause(min(30, max(0, deadline - clock())))
    while True:
        try:
            with send(request, timeout=10) as response:
                if response.status in (200, 202, 204):
                    # Keep trying if the provider accepted but did not terminate.
                    pause(20)
        except OSError:
            pause(15)


if __name__ == "__main__":
    arm(os.environ["CONTAINER_ID"], os.environ["CONTAINER_API_KEY"], int(sys.argv[1]))
