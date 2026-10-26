"""Optional "remember the Binance key on this PC" for real trading.

The key is encrypted with Windows DPAPI for the current Windows user (CryptProtectData), so the file is useless
on another PC or under another Windows account. It lives in TradeGuard/.secrets/ (excluded from git and backups),
is written only when the owner ticks the checkbox and is deleted by "Забыть ключ". Restoring the key only
connects; real entries stay off until the owner presses Start. The key is never logged or returned by the API.
Moved from backend/multi_market on 26.10.2026: file path and ENTROPY must stay the same, or the saved key and the
Telegram token (same DPAPI scheme) can no longer be read.
"""
import ctypes
import json
import sys
from pathlib import Path

FILE = Path(__file__).resolve().parents[2]/'.secrets'/'binance_real_key.dpapi'
ENTROPY = b'TradeGuard multi_market real key v1'


class _Blob(ctypes.Structure):
    _fields_ = [('cbData', ctypes.c_uint32), ('pbData', ctypes.POINTER(ctypes.c_char))]


def available():
    return sys.platform == 'win32'


def _call(name, data):
    crypt32, kernel32 = ctypes.windll.crypt32, ctypes.windll.kernel32
    source = ctypes.create_string_buffer(data, len(data))
    entropy = ctypes.create_string_buffer(ENTROPY, len(ENTROPY))
    blob_in = _Blob(len(data), ctypes.cast(source, ctypes.POINTER(ctypes.c_char)))
    blob_entropy = _Blob(len(ENTROPY), ctypes.cast(entropy, ctypes.POINTER(ctypes.c_char)))
    blob_out = _Blob()
    # CRYPTPROTECT_UI_FORBIDDEN = 1: never show a prompt, fail instead.
    if not getattr(crypt32, name)(ctypes.byref(blob_in), None, ctypes.byref(blob_entropy), None, None, 1,
                                  ctypes.byref(blob_out)):
        raise OSError('DPAPI failed')
    try:
        return ctypes.string_at(blob_out.pbData, blob_out.cbData)
    finally:
        kernel32.LocalFree(blob_out.pbData)


def saved():
    return FILE.exists()


def save(key, secret):
    if not available():
        raise OSError('DPAPI is only available on Windows')
    blob = _call('CryptProtectData', json.dumps({'api_key': key, 'api_secret': secret}).encode())
    FILE.parent.mkdir(parents=True, exist_ok=True)
    temp = FILE.with_suffix('.tmp')
    temp.write_bytes(blob)
    temp.replace(FILE)


def load():
    """(key, secret) or None when nothing is saved. Raises OSError/ValueError when the file cannot be decrypted."""
    if not FILE.exists():
        return None
    if not available():
        raise OSError('DPAPI is only available on Windows')
    value = json.loads(_call('CryptUnprotectData', FILE.read_bytes()))
    return value['api_key'], value['api_secret']


def forget():
    FILE.unlink(missing_ok=True)
