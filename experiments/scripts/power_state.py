"""Record AC/battery state and GPU performance state alongside timing experiments."""
import json, subprocess, sys
def power_state():
    ps = subprocess.run(["powershell", "-NoProfile", "-c",
                         "(Get-CimInstance Win32_Battery).BatteryStatus"], capture_output=True, text=True).stdout.strip()
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=pstate,power.draw,power.limit,clocks.sm",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    # Win32_Battery.BatteryStatus: 1 = discharging (on battery), 2 = on AC
    return {"battery_status": ps, "on_ac": ps != "1", "gpu": gpu}
if __name__ == "__main__":
    print(json.dumps(power_state()))
