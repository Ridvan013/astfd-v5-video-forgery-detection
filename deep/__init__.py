"""ASTFD-Net: learned fusion of RGB appearance and ASTFD forensic evidence."""
import sys


def boost():
    """Opt this process out of Windows power throttling (EcoQoS).

    Processes started without a foreground window are scheduled in efficiency
    mode, which made every CPU-side step roughly three times slower here.
    No effect on other operating systems.
    """
    if sys.platform != 'win32':
        return
    import ctypes
    from ctypes import wintypes

    class PowerThrottling(ctypes.Structure):
        _fields_ = [('Version', ctypes.c_ulong), ('ControlMask', ctypes.c_ulong), ('StateMask', ctypes.c_ulong)]

    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
    process = kernel.GetCurrentProcess()
    state = PowerThrottling(1, 1, 0)  # control execution-speed throttling, state = off
    kernel.SetProcessInformation(process, 4, ctypes.byref(state), ctypes.sizeof(state))
    # Background processes also get a low memory priority, so their pages are
    # trimmed to the pagefile first when RAM is tight. Ask for normal priority (5).
    memory_priority = ctypes.c_ulong(5)
    kernel.SetProcessInformation(process, 0, ctypes.byref(memory_priority), ctypes.sizeof(memory_priority))
    kernel.SetPriorityClass.argtypes = [wintypes.HANDLE, ctypes.c_ulong]
    kernel.SetPriorityClass(process, 0x8000)  # ABOVE_NORMAL_PRIORITY_CLASS
