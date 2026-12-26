#!/usr/bin/env bash
# Shared helper to save and restore Lenovo Yoga Gen 6 fan level and CpuGuard state.
# Source this file, then call:
#   power_env_save
#   trap 'power_env_restore [sleep_sec]' EXIT

ORIG_FAN_LEVEL="auto"
ORIG_OVERRIDE_ACTIVE="false"
ORIG_PL1=""
ORIG_PL2=""
ORIG_TAU=""

power_env_save() {
    ORIG_FAN_LEVEL="$(awk '/^level:/{print $2; exit}' /proc/acpi/ibm/fan 2>/dev/null || echo 'auto')"
    ORIG_OVERRIDE_ACTIVE="false"
    ORIG_PL1=""
    ORIG_PL2=""
    ORIG_TAU=""
    if [[ -f /etc/cpuguard/override.flag ]]; then
        ORIG_OVERRIDE_ACTIVE="$(awk -F= '/^OVERRIDE_ACTIVE=/{print $2; exit}' /etc/cpuguard/override.flag 2>/dev/null || echo 'false')"
        ORIG_PL1="$(awk -F= '/^PL1=/{print $2; exit}' /etc/cpuguard/override.flag 2>/dev/null || echo '')"
        ORIG_PL2="$(awk -F= '/^PL2=/{print $2; exit}' /etc/cpuguard/override.flag 2>/dev/null || echo '')"
        ORIG_TAU="$(awk -F= '/^TAU=/{print $2; exit}' /etc/cpuguard/override.flag 2>/dev/null || echo '')"
    fi
    echo "[power_env] Saved state: fan=$ORIG_FAN_LEVEL override=$ORIG_OVERRIDE_ACTIVE PL1=${ORIG_PL1:-default} PL2=${ORIG_PL2:-default} TAU=${ORIG_TAU:-default}"
}

power_env_restore() {
    local sleep_sec="${1:-0}"
    echo "[power_env] Restoring original fan ($ORIG_FAN_LEVEL) and cpuguard state..."
    if [[ "$ORIG_OVERRIDE_ACTIVE" == "true" && -n "$ORIG_PL1" && -n "$ORIG_PL2" && -n "$ORIG_TAU" ]]; then
        cpuguard set "$ORIG_PL1" "$ORIG_PL2" "$ORIG_TAU" --override-conf >/dev/null || true
    else
        cpuguard clear-override-conf-flag >/dev/null || true
    fi
    fan_yoga_gen6 level "$ORIG_FAN_LEVEL" >/dev/null || true
    if [[ "$sleep_sec" -gt 0 ]]; then
        sleep "$sleep_sec"
    fi
}
