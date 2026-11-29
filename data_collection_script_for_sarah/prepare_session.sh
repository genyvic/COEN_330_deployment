#!/usr/bin/env bash
# prepare_session.sh - run right before each data-collection session.
# Stops background jobs that would distort the power readings (until next reboot),
# fixes the power profile and checks the laptop is on AC power.
# Usage:  bash prepare_session.sh
set -u

echo "=== Stopping automatic updates and background timers (until reboot) ==="
for s in unattended-upgrades apt-daily.timer apt-daily-upgrade.timer \
         fwupd-refresh.timer man-db.timer motd-news.timer packagekit; do
    sudo systemctl stop "$s" 2>/dev/null && echo "  stopped $s"
done
command -v snap >/dev/null && sudo snap refresh --hold=24h >/dev/null 2>&1 \
    && echo "  snap auto-refresh held for 24 h"

echo "=== Freeing a hardware counter for perf (until reboot) ==="
# the NMI watchdog permanently uses one hardware counter that perf needs
sudo sysctl -q kernel.nmi_watchdog=0 && echo "  NMI watchdog off"

echo "=== Power profile ==="
if command -v powerprofilesctl >/dev/null; then
    sudo powerprofilesctl set balanced
    echo "  profile: $(powerprofilesctl get)"
else
    echo "  governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null)"
fi

echo "=== Power source ==="
for b in /sys/class/power_supply/BAT*; do
    [ -e "$b" ] || continue
    S=$(cat "$b/status"); C=$(cat "$b/capacity")
    echo "  battery: $S, $C%"
    [ "$S" = "Discharging" ] && echo "  >>> WARNING: plug in the charger before collecting data <<<"
done

echo "=== Background activity (should be close to idle) ==="
top -bn1 | head -12 | tail -6

cat <<'EOF'

Ready. Close the browser and other apps, keep the lid open, then run:
    sudo python3 collect_dataset.py --list              # just show the jobs
    sudo systemd-inhibit --what=sleep:idle python3 collect_dataset.py   # full run, both modes (~14-16 hours)
Afterwards, give the files back to your user:  sudo chown -R $USER: .
EOF
