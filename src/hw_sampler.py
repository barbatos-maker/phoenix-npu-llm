# 1 Hz hardware sampler, read-only, nothing installed:
#   AMD ADL performance log (atiadlxx.dll from the Radeon driver): APU power, temperatures, clocks, GPU activity
#   Windows PDH counters: RAPL package/core power, CPU effective clock and load, GPU/NPU engine utilization
import argparse
import csv
import ctypes
import os
import re
import time
from ctypes import wintypes

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--stop-file", required=True)
ap.add_argument("--hot-file", required=True)
ap.add_argument("--hot-c", type=float, default=95.0)
ap.add_argument("--interval", type=float, default=1.0)
ap.add_argument("--max-seconds", type=float, default=3600)
ap.add_argument("--gpu-luid", default="auto", help="adapter LUID of the GPU (changes at every boot; auto = the "
                "adapter with the most engine types)")
ap.add_argument("--npu-luid", default="auto", help="adapter LUID of the NPU (auto = an adapter with compute engines only)")
args = ap.parse_args()

# ---------------------------------------------------------------- ADL
ADL_NAMES = {1: "gfx_clk", 2: "mem_clk", 3: "soc_clk", 7: "vcn_clk", 8: "temp_edge", 16: "soc_mV", 17: "soc_power",
             19: "gfx_activity", 21: "gfx_mV", 23: "asic_power", 27: "temp_hotspot", 28: "temp_gfx", 29: "temp_soc",
             30: "gfx_power", 31: "gfx_current", 32: "temp_cpu", 33: "cpu_power", 34: "cpu_clk", 35: "throttle",
             44: "fclk"}


class AdapterInfo(ctypes.Structure):
    _fields_ = [("iSize", ctypes.c_int), ("iAdapterIndex", ctypes.c_int), ("strUDID", ctypes.c_char * 256),
                ("iBusNumber", ctypes.c_int), ("iDeviceNumber", ctypes.c_int), ("iFunctionNumber", ctypes.c_int),
                ("iVendorID", ctypes.c_int), ("strAdapterName", ctypes.c_char * 256), ("strDisplayName", ctypes.c_char * 256),
                ("iPresent", ctypes.c_int), ("iExist", ctypes.c_int), ("strDriverPath", ctypes.c_char * 256),
                ("strDriverPathExt", ctypes.c_char * 256), ("strPNPString", ctypes.c_char * 256), ("iOSDisplayIndex", ctypes.c_int)]


class Sensor(ctypes.Structure):
    _fields_ = [("supported", ctypes.c_int), ("value", ctypes.c_int)]


class PMLog(ctypes.Structure):
    _fields_ = [("size", ctypes.c_int), ("sensors", Sensor * 256)]


adl = ctypes.WinDLL("atiadlxx.dll")
_crt = ctypes.CDLL("msvcrt")
_crt.malloc.restype = ctypes.c_void_p
_malloc_cb = ctypes.WINFUNCTYPE(ctypes.c_void_p, ctypes.c_int)(lambda n: _crt.malloc(n))
adl_ctx = ctypes.c_void_p()
assert adl.ADL2_Main_Control_Create(_malloc_cb, 1, ctypes.byref(adl_ctx)) == 0, "ADL init failed"
n_ad = ctypes.c_int()
adl.ADL2_Adapter_NumberOfAdapters_Get(adl_ctx, ctypes.byref(n_ad))
infos = (AdapterInfo * max(n_ad.value, 1))()
for a in infos:
    a.iSize = ctypes.sizeof(AdapterInfo)
adl.ADL2_Adapter_AdapterInfo_Get(adl_ctx, infos, ctypes.sizeof(infos))
ADL_INDEX = infos[0].iAdapterIndex
pmlog = PMLog()


def read_adl():
    pmlog.size = ctypes.sizeof(PMLog)
    if adl.ADL2_New_QueryPMLogData_Get(adl_ctx, ADL_INDEX, ctypes.byref(pmlog)) != 0:
        return {}
    return {f"adl_{name}": pmlog.sensors[i].value for i, name in ADL_NAMES.items() if pmlog.sensors[i].supported}


# ---------------------------------------------------------------- PDH
pdh = ctypes.WinDLL("pdh.dll")
PDH_FMT = 0x00000200 | 0x00008000  # double, no cap at 100
PDH_MORE_DATA = 0x800007D2


class FmtValue(ctypes.Structure):
    _fields_ = [("CStatus", wintypes.DWORD), ("dbl", ctypes.c_double)]


class FmtItem(ctypes.Structure):
    _fields_ = [("szName", wintypes.LPWSTR), ("FmtValue", FmtValue)]


hq = ctypes.c_void_p()
pdh.PdhOpenQueryW(None, None, ctypes.byref(hq))


def add(path):
    h = ctypes.c_void_p()
    rc = pdh.PdhAddEnglishCounterW(hq, ctypes.c_wchar_p(path), None, ctypes.byref(h))
    if rc != 0:
        print(f"PdhAddEnglishCounterW {rc & 0xFFFFFFFF:#x}: {path}", flush=True)
        return None
    return h


def value(h):
    v = FmtValue()
    if h is None or pdh.PdhGetFormattedCounterValue(h, PDH_FMT, None, ctypes.byref(v)) != 0 or v.CStatus not in (0, 1):
        return None
    return v.dbl


def array(h):
    if h is None:
        return {}
    size, count = wintypes.DWORD(0), wintypes.DWORD(0)
    rc = pdh.PdhGetFormattedCounterArrayW(h, PDH_FMT, ctypes.byref(size), ctypes.byref(count), None) & 0xFFFFFFFF
    if rc != PDH_MORE_DATA:
        return {}
    buf = (ctypes.c_byte * size.value)()
    if pdh.PdhGetFormattedCounterArrayW(h, PDH_FMT, ctypes.byref(size), ctypes.byref(count), buf) != 0:
        return {}
    items = ctypes.cast(buf, ctypes.POINTER(FmtItem))
    return {items[i].szName: items[i].FmtValue.dbl for i in range(count.value) if items[i].FmtValue.CStatus in (0, 1)}


C_PKG = add(r"\Energy Meter(RAPL_Package0_PKG)\Power")
C_RAPL = add(r"\Energy Meter(*)\Power")
C_PERF = add(r"\Processor Information(_Total)\% Processor Performance")
C_FREQ = add(r"\Processor Information(_Total)\Processor Frequency")
C_UTIL = add(r"\Processor Information(_Total)\% Processor Utility")
C_ENG = add(r"\GPU Engine(*)\Utilization Percentage")
ENG_RE = re.compile(r"luid_0x[0-9a-fA-F]+_(0x[0-9a-fA-F]+)_phys_\d+_eng_\d+_engtype_(.*)$")


def read_pdh():
    row = {}
    pkg = value(C_PKG)
    row["rapl_pkg_W"] = None if pkg is None else round(pkg / 1000.0, 3)
    cores = [v for k, v in array(C_RAPL).items() if k.endswith("_CORE")]
    if cores:
        row["rapl_cores_W"] = round(sum(cores) / 1000.0, 3)
        row["rapl_core_max_W"] = round(max(cores) / 1000.0, 3)
    perf, freq = value(C_PERF), value(C_FREQ)
    if perf is not None and freq is not None:
        row["cpu_eff_MHz"] = round(perf * freq / 100.0)
    util = value(C_UTIL)
    row["cpu_util_pct"] = None if util is None else round(util, 1)
    eng = {}
    for name, v in array(C_ENG).items():
        m = ENG_RE.search(name)
        if m:
            key = (m.group(1).upper(), m.group(2))
            eng[key] = eng.get(key, 0.0) + v
    if args.gpu_luid == "auto" or args.npu_luid == "auto":  # found once both kinds of adapter show up
        kinds = {}
        for (l, t) in eng:
            kinds.setdefault(l, set()).add(t.lower())
        if args.gpu_luid == "auto" and kinds:
            args.gpu_luid = max(kinds, key=lambda x: len(kinds[x]))
        if args.npu_luid == "auto":
            args.npu_luid = next((x for x, ts in kinds.items() if x != args.gpu_luid and ts
                                  and all(t.startswith("compute") for t in ts)), "auto")
    gl, nl = args.gpu_luid.upper().replace("0X", "0x"), args.npu_luid.upper().replace("0X", "0x")
    g = [v for (l, t), v in eng.items() if l.upper() == gl.upper()]
    n = [v for (l, t), v in eng.items() if l.upper() == nl.upper()]
    row["gpu_engine_max_pct"] = round(min(100.0, max(g)), 1) if g else 0.0
    row["npu_engine_pct"] = round(min(100.0, max(n)), 1) if n else 0.0
    return row


# ---------------------------------------------------------------- loop
pdh.PdhCollectQueryData(hq)
time.sleep(args.interval)
t_start = time.time()
writer = None
with open(args.out, "w", newline="", encoding="utf-8") as f:
    next_t = time.time()
    while not os.path.exists(args.stop_file) and time.time() - t_start < args.max_seconds:
        pdh.PdhCollectQueryData(hq)
        row = {"t": round(time.time(), 3)}
        row.update(read_pdh())
        row.update(read_adl())
        if writer is None:
            fields = list(row.keys())
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
        writer.writerow(row)
        f.flush()
        hot = max([row.get(k) or 0 for k in ("adl_temp_cpu", "adl_temp_gfx", "adl_temp_soc", "adl_temp_hotspot")])
        if hot >= args.hot_c:
            open(args.hot_file, "w").write(f"{row['t']} {hot}\n")
        next_t += args.interval
        time.sleep(max(0.0, next_t - time.time()))
adl.ADL2_Main_Control_Destroy(adl_ctx)
pdh.PdhCloseQuery(hq)
print("SAMPLER_DONE", flush=True)
