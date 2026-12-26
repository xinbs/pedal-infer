"""Sample Windows PDH counters on the Qwen4 5900X profile during one diagnostic run."""
import ctypes as c
import csv
import time
from contextlib import contextmanager


class Value(c.Structure):
    _fields_ = [("status", c.c_uint32), ("value", c.c_double)]


@contextmanager
def frequency_samples(path):
    from threading import Event, Thread

    pdh = c.WinDLL("pdh")
    query = c.c_void_p()
    stop = Event()
    counters = []

    def check(status):
        if status:
            raise OSError("PDH status %#x" % (status & 0xffffffff))

    check(pdh.PdhOpenQueryW(None, 0, c.byref(query)))
    try:
        for core in (14, 16, 18, 20, 22):
            group = []
            for metric in ("Processor Frequency", "% Processor Performance", "% Processor Time"):
                handle = c.c_void_p()
                name = rf"\Processor Information(0,{core})\{metric}"
                check(pdh.PdhAddEnglishCounterW(query, name, 0, c.byref(handle)))
                group.append(handle)
            counters.append((core, group))
        check(pdh.PdhCollectQueryData(query))
        with open(path, "x", newline="", encoding="ascii") as stream:
            writer = csv.writer(stream)
            writer.writerow(("time", "core", "reported_mhz", "performance_pct", "busy_pct"))

            def sample():
                while not stop.wait(.5):
                    if pdh.PdhCollectQueryData(query):
                        continue
                    stamp = time.perf_counter()
                    for core, group in counters:
                        values = []
                        for handle in group:
                            item = Value()
                            error = pdh.PdhGetFormattedCounterValue(handle, 0x8200, None, c.byref(item))
                            values.append(None if error or item.status > 1 else round(item.value, 3))
                        writer.writerow((stamp, core, *values))
                    stream.flush()

            thread = Thread(target=sample)
            thread.start()
            try:
                yield
            finally:
                stop.set()
                thread.join()
    finally:
        pdh.PdhCloseQuery(query)
