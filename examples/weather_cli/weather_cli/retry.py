"""Retry helper with exponential backoff."""

import time


def with_retries(func, attempts, base_delay=0.5):
    """Call func until it succeeds or attempts run out.

    The delay doubles after every failure, 0.5 s, 1 s, 2 s and so on.
    """
    last_error = None
    for attempt in range(attempts):
        try:
            return func()
        except ConnectionError as error:
            last_error = error
            time.sleep(base_delay * (2 ** attempt))
    raise last_error
