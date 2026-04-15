import multiprocessing as mp

class TimeoutError(Exception):
    """Custom timeout exception."""
    pass


def _timeout_wrapper(func, args, kwargs, queue):
    try:
        result = func(*args, **kwargs)
        queue.put(("result", result))
    except Exception as e:
        import traceback
        queue.put(("error", (e, traceback.format_exc())))


def run_with_timeout(func, *args, timeout_seconds, **kwargs):
    queue = mp.Queue()
    process = mp.Process(
        target=_timeout_wrapper,
        args=(func, args, kwargs, queue),
    )
    process.start()
    process.join(timeout_seconds)

    if process.is_alive():
        process.terminate()
        process.join()
        raise TimeoutError(f"Function '{func.__name__}' exceeded {timeout_seconds}s timeout")

    if queue.empty():
        raise RuntimeError("Child process crashed or returned nothing")

    status, value = queue.get()
    if status == "error":
        e, tb = value
        print("Child process traceback:\n", tb)
        raise e

    return value


