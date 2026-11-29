"""
measure.py - the two things the desktop app measures, the same way on Windows and Linux.

  detect_cpu_spike()    waits until an app starts doing real work
  get_feature_values()  measures the CPU speed for 5 seconds (the model's input)

The only part that is different on each system is how we read the speed of each
CPU core. That lives in measure_windows.py and measure_linux.py.
"""
import os
import time

import psutil


def detect_cpu_spike(ignore=(), skip=(), threshold=80, check_every=0.5, stop=None):
    """Waits until an app starts a job, then returns its name.

    How we decide that an app "started a job":
      - every half second, we look at how much CPU each app is using
        (100 % = one core fully busy, like the CPU column in Task Manager or `top`)
      - an app using 80 % or more is busy
      - it has to be busy at 2 checks in a row (so for about 1 second);
        short bursts, like opening a window or loading a web page, don't count

    ignore: apps that are never measured (the system's own background programs)
    skip:   apps we just measured (the app gives each one a 2-minute break)
    stop:   a function that returns True when we should stop waiting

    Returns the names of the busy apps (usually just one), or [] if stopped.
    """
    my_pid = os.getpid()          # never measure ourselves
    busy_last_check = set()

    while not (stop and stop()):
        # Add up the CPU use of each app (one app can have several processes)
        cpu_by_app = {}
        for proc in psutil.process_iter(["name", "cpu_percent"]):
            name = proc.info["name"]
            if not name or proc.pid == my_pid or name in ignore or name in skip:
                continue
            cpu_by_app[name] = cpu_by_app.get(name, 0) + (proc.info["cpu_percent"] or 0)

        busy_now = {name for name, cpu in cpu_by_app.items() if cpu >= threshold}

        # Busy now AND at the last check = a real job
        started = busy_now & busy_last_check
        if started:
            return sorted(started)

        busy_last_check = busy_now
        time.sleep(check_every)
    return []


def get_feature_values(read_core_speeds, seconds=5, on_second=None):
    """Measures the CPU for 5 seconds and returns the model's input.

    In our dataset, the CPU speed is "cycles / CPU time" of the program: the average
    speed of the cores while they were working. We get the same thing here by taking
    the speed of each core, weighted by how busy that core was during the second.

    read_core_speeds: a function that returns the current speed of each core (MHz)
    on_second:        optional, called after each second as on_second(second, speed)
    """
    read_core_speeds()                  # the first reading only starts the counters
    psutil.cpu_percent(percpu=True)

    speeds_per_second = []
    for second in range(1, seconds + 1):
        time.sleep(1)
        core_speeds = read_core_speeds()
        core_busy = psutil.cpu_percent(percpu=True)      # % busy of each core

        if sum(core_busy) > 1:
            speed = sum(s * b for s, b in zip(core_speeds, core_busy)) / sum(core_busy)
        else:                                            # nothing is running at all
            speed = sum(core_speeds) / len(core_speeds)

        speeds_per_second.append(speed)
        if on_second:
            on_second(second, speed)

    return {"cpu_freq_mhz_mean": sum(speeds_per_second) / len(speeds_per_second)}


class SpeedNotAvailable(Exception):
    """This computer doesn't tell us its CPU speed (common in virtual machines)."""
