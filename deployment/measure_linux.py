"""
measure_linux.py - measuring on Linux.

Linux writes the current speed of each core in a small file:
    /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq   (in kHz)
Anyone can read these files, so no sudo is needed.
"""
import os

import psutil

import measure

CPU_FOLDER = "/sys/devices/system/cpu"

# Linux's own background programs: they sometimes use a lot of CPU,
# but they are not something you would turn power-saver mode on for.
IGNORE = {
    "Xorg", "Xwayland", "gnome-shell", "systemd", "systemd-journald", "snapd",
    "packagekitd", "tracker-miner-fs-3", "update-notifier", "unattended-upgr",
    "apt", "apt-get", "dpkg", "fwupd", "vmtoolsd", "pulseaudio", "pipewire",
}


def read_core_speeds():
    """Current speed of each CPU core, in MHz."""
    speeds = []
    for core in range(psutil.cpu_count()):
        path = os.path.join(CPU_FOLDER, f"cpu{core}", "cpufreq", "scaling_cur_freq")
        try:
            with open(path) as f:
                speeds.append(int(f.read()) / 1000)      # kHz -> MHz
        except (OSError, ValueError):
            pass                                         # this core is offline
    if not speeds:
        raise measure.SpeedNotAvailable(
            "Linux doesn't report the CPU speed on this computer "
            "(this happens in most virtual machines).")
    return speeds


def get_feature_values(on_second=None):
    return measure.get_feature_values(read_core_speeds, on_second=on_second)


def detect_cpu_spike(skip=(), stop=None):
    return measure.detect_cpu_spike(ignore=IGNORE, skip=skip, stop=stop)
