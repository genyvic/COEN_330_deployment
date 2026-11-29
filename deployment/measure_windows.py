"""
measure_windows.py - measuring on Windows.

The CPU speed comes from the same Windows counters Task Manager uses:
    real speed = base speed x "% Processor Performance" / 100
("% Processor Performance" goes above 100 % when the CPU is in turbo.)

Note: psutil.cpu_freq() is NOT used, because on Windows it never goes above the
base speed, so it misses turbo.
"""
import measure

# Windows' own background programs: they sometimes use a lot of CPU,
# but they are not something you would turn power-saver mode on for.
IGNORE = {
    "System Idle Process", "System", "Registry", "dwm.exe", "explorer.exe",
    "MsMpEng.exe",                                   # Windows Defender
    "SearchIndexer.exe", "SearchProtocolHost.exe",   # search indexing
    "TiWorker.exe", "TrustedInstaller.exe", "MoUsoCoreWorker.exe",   # Windows Update
    "svchost.exe", "WmiPrvSE.exe", "csrss.exe", "audiodg.exe", "Taskmgr.exe",
}

_query = None


def read_core_speeds():
    """Current speed of each CPU core, in MHz."""
    global _query, _performance, _base
    import win32pdh   # from the pywin32 package

    if _query is None:
        # English names work on any Windows language (French, English...)
        _query = win32pdh.OpenQuery()
        _performance = win32pdh.AddEnglishCounter(
            _query, r"\Processor Information(*)\% Processor Performance")
        _base = win32pdh.AddEnglishCounter(
            _query, r"\Processor Information(*)\Processor Frequency")

    win32pdh.CollectQueryData(_query)
    try:
        performance = win32pdh.GetFormattedCounterArray(_performance, win32pdh.PDH_FMT_DOUBLE)
        base = win32pdh.GetFormattedCounterArray(_base, win32pdh.PDH_FMT_DOUBLE)
    except win32pdh.error:
        return [0.0]      # the very first reading has no value yet

    # The cores are named "0,0", "0,1", ... (plus totals, which we skip)
    cores = sorted((name for name in base if "_Total" not in name),
                   key=lambda name: [int(part) for part in name.split(",")])
    if not cores:
        raise measure.SpeedNotAvailable("Windows doesn't report the CPU speed on this computer.")
    return [base[c] * performance[c] / 100 for c in cores]


def get_feature_values(on_second=None):
    return measure.get_feature_values(read_core_speeds, on_second=on_second)


def detect_cpu_spike(skip=(), stop=None):
    return measure.detect_cpu_spike(ignore=IGNORE, skip=skip, stop=stop)
