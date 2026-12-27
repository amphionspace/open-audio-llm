"""Wait for a same-host flock, including on FUSE mounts that return EAGAIN."""

import argparse
import fcntl
import time

LOCK_RETRY_SECONDS = 0.5


def lock_exclusive(lock, *, timeout=None):
    """The caller keeps the descriptor open throughout the critical section."""
    deadline = None if timeout is None else time.monotonic() + timeout
    while True:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            delay = LOCK_RETRY_SECONDS
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Timed out waiting {timeout}s for exclusive lock on fd {lock}") from None
                delay = min(delay, remaining)
            time.sleep(delay)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fd", type=int, help="Open descriptor inherited from the submitting shell")
    parser.add_argument("--timeout", required=True, type=int, help="Maximum wait in seconds")
    args = parser.parse_args()
    if args.timeout < 0:
        parser.error("--timeout must be non-negative")
    try:
        lock_exclusive(args.fd, timeout=args.timeout)
    except TimeoutError as error:
        raise SystemExit(str(error))
