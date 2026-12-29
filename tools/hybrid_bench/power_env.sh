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
POWER_ENV_SAVED=0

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
    POWER_ENV_SAVED=1
    echo "[power_env] Saved state: fan=$ORIG_FAN_LEVEL override=$ORIG_OVERRIDE_ACTIVE PL1=${ORIG_PL1:-default} PL2=${ORIG_PL2:-default} TAU=${ORIG_TAU:-default}"
}

power_env_restore() {
    if [[ "${POWER_ENV_SAVED:-0}" -ne 1 ]]; then
        return 0
    fi
    POWER_ENV_SAVED=0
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

# Save state and lock fan level 3 + 15W TDP (PL1=PL2=15W, Tau=100s).
# Caller should install: trap 'power_env_restore 0' EXIT
power_env_lock_15w() {
    local tag="${1:-power_env}"
    power_env_save
    echo "[${tag}] Setting fan level 3 and cpuguard 15 15 100 --override-conf..."
    fan_yoga_gen6 level 3 >/dev/null
    cpuguard set 15 15 100 --override-conf >/dev/null
    sleep 2
}
