"""Race-resistant, no-follow reads for timestamp capture verification.

Windows reads are limited to fixed NTFS volumes. Every path component is opened
without following reparse points and retained with sharing that denies writes
and rename/delete access until the requested file has been read. POSIX reads use
directory-relative openat traversal with O_NOFOLLOW. Unsupported filesystems fail
closed.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path


def _absolute(path: str | Path) -> Path:
    return Path(os.path.abspath(os.fspath(Path(path).expanduser())))


def _validate_relative_path(candidate: Path, root: Path) -> tuple[Path, ...]:
    candidate = _absolute(candidate)
    root = _absolute(root)
    try:
        relative = candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError("Requested file is outside the authorized root.") from exc
    parts = relative.parts
    if not parts or any(
        part in ("", ".", "..") or "\x00" in part or ":" in part
        or part.endswith((".", " "))
        for part in parts
    ):
        raise ValueError("Requested file path contains an unsafe component.")
    return parts


def read_file_bytes_no_follow(
    candidate: str | Path,
    *,
    root: str | Path,
    max_bytes: int,
) -> bytes:
    """Read one regular file beneath root through a stable OS handle.

    The digest and every later cryptographic operation must consume the returned
    bytes, never reopen ``candidate``. File bytes remain stable as an immutable
    Python value even if the directory entry changes after this function returns.
    """
    if not isinstance(max_bytes, int) or max_bytes < 0:
        raise ValueError("A non-negative file size limit is required.")
    candidate_path = _absolute(candidate)
    root_path = _absolute(root)
    relative_parts = _validate_relative_path(candidate_path, root_path)
    if os.name == "nt":
        return _read_windows(candidate_path, root_path, relative_parts, max_bytes)
    if os.name == "posix":
        return _read_posix(root_path, relative_parts, max_bytes)
    raise OSError("Race-resistant capture reads are unsupported on this platform.")


def _read_posix(root: Path, parts: tuple[str, ...], max_bytes: int) -> bytes:
    required = ("O_NOFOLLOW", "O_DIRECTORY", "O_CLOEXEC")
    if any(not hasattr(os, name) for name in required) or not hasattr(os, "supports_dir_fd"):
        raise OSError("This POSIX platform lacks required no-follow directory-handle support.")
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    file_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
    handles: list[int] = []
    try:
        current = os.open(root.anchor or os.sep, directory_flags)
        handles.append(current)
        for part in root.parts[1:]:
            current = os.open(part, directory_flags, dir_fd=current)
            handles.append(current)
            if not stat.S_ISDIR(os.fstat(current).st_mode):
                raise OSError("Capture root contains a non-directory component.")

        for part in parts[:-1]:
            current = os.open(part, directory_flags, dir_fd=current)
            handles.append(current)
            if not stat.S_ISDIR(os.fstat(current).st_mode):
                raise OSError("Capture path contains a non-directory component.")

        file_fd = os.open(parts[-1], file_flags, dir_fd=current)
        handles.append(file_fd)
        before = os.fstat(file_fd)
        if not stat.S_ISREG(before.st_mode) or before.st_size > max_bytes:
            raise OSError("Capture file is not regular or exceeds its size limit.")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(file_fd, min(1024 * 1024, max_bytes + 1 - total))
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise OSError("Capture file exceeds its size limit.")
            chunks.append(chunk)
        after = os.fstat(file_fd)
        if (before.st_dev, before.st_ino, before.st_size) != (
            after.st_dev, after.st_ino, after.st_size
        ) or total != before.st_size:
            raise OSError("Capture file changed while it was being read.")
        return b"".join(chunks)
    finally:
        for handle in reversed(handles):
            try:
                os.close(handle)
            except OSError:
                pass


def _read_windows(
    candidate: Path, root: Path, parts: tuple[str, ...], max_bytes: int
) -> bytes:
    import ctypes
    from ctypes import wintypes

    if len(root.drive) != 2 or not root.anchor.endswith(("\\", "/")):
        raise OSError("Windows capture reads require a local drive-letter NTFS path.")

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    create_file = kernel32.CreateFileW
    create_file.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    ]
    create_file.restype = wintypes.HANDLE
    close_handle = kernel32.CloseHandle
    close_handle.argtypes = [wintypes.HANDLE]
    close_handle.restype = wintypes.BOOL
    get_info = kernel32.GetFileInformationByHandle

    class _FileTime(ctypes.Structure):
        _fields_ = [("low", wintypes.DWORD), ("high", wintypes.DWORD)]

    class _ByHandleInfo(ctypes.Structure):
        _fields_ = [
            ("attributes", wintypes.DWORD),
            ("creation", _FileTime),
            ("access", _FileTime),
            ("write", _FileTime),
            ("volume_serial", wintypes.DWORD),
            ("size_high", wintypes.DWORD),
            ("size_low", wintypes.DWORD),
            ("links", wintypes.DWORD),
            ("index_high", wintypes.DWORD),
            ("index_low", wintypes.DWORD),
        ]

    get_info.argtypes = [wintypes.HANDLE, ctypes.POINTER(_ByHandleInfo)]
    get_info.restype = wintypes.BOOL
    read_file = kernel32.ReadFile
    read_file.argtypes = [
        wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID,
    ]
    read_file.restype = wintypes.BOOL
    get_volume_info = kernel32.GetVolumeInformationW
    get_volume_info.argtypes = [
        wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(wintypes.DWORD), wintypes.LPWSTR, wintypes.DWORD,
    ]
    get_volume_info.restype = wintypes.BOOL
    get_drive_type = kernel32.GetDriveTypeW
    get_drive_type.argtypes = [wintypes.LPCWSTR]
    get_drive_type.restype = wintypes.UINT

    volume_name = ctypes.create_unicode_buffer(261)
    filesystem_name = ctypes.create_unicode_buffer(261)
    serial = wintypes.DWORD()
    max_component = wintypes.DWORD()
    flags = wintypes.DWORD()
    drive_root = root.anchor
    if not get_volume_info(
        drive_root, volume_name, len(volume_name), ctypes.byref(serial),
        ctypes.byref(max_component), ctypes.byref(flags),
        filesystem_name, len(filesystem_name),
    ) or filesystem_name.value.upper() != "NTFS" or get_drive_type(drive_root) != 3:
        raise OSError("Race-resistant capture verification requires a local NTFS volume.")

    INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
    GENERIC_READ = 0x80000000
    FILE_SHARE_READ = 0x00000001
    OPEN_EXISTING = 3
    FILE_FLAG_OPEN_REPARSE_POINT = 0x00200000
    FILE_FLAG_BACKUP_SEMANTICS = 0x02000000
    FILE_ATTRIBUTE_DIRECTORY = 0x00000010
    FILE_ATTRIBUTE_REPARSE_POINT = 0x00000400
    ERROR_HANDLE_EOF = 38
    handles: list[int] = []

    def open_component(path: Path, directory: bool) -> int:
        flags_and_attributes = FILE_FLAG_OPEN_REPARSE_POINT
        if directory:
            flags_and_attributes |= FILE_FLAG_BACKUP_SEMANTICS
        handle = create_file(
            str(path), GENERIC_READ, FILE_SHARE_READ, None,
            OPEN_EXISTING, flags_and_attributes, None,
        )
        value = ctypes.cast(handle, ctypes.c_void_p).value
        if value in (None, INVALID_HANDLE_VALUE):
            raise ctypes.WinError(ctypes.get_last_error())
        handles.append(value)
        info = _ByHandleInfo()
        if not get_info(wintypes.HANDLE(value), ctypes.byref(info)):
            raise ctypes.WinError(ctypes.get_last_error())
        if info.attributes & FILE_ATTRIBUTE_REPARSE_POINT:
            raise OSError("Capture path contains a Windows reparse point.")
        is_directory = bool(info.attributes & FILE_ATTRIBUTE_DIRECTORY)
        if is_directory != directory:
            raise OSError("Capture path component has an unexpected file type.")
        return value

    try:
        current_path = Path(root.anchor)
        current_handle = open_component(current_path, True)
        for part in root.parts[1:]:
            current_path = current_path / part
            current_handle = open_component(current_path, True)

        for part in parts[:-1]:
            current_path = current_path / part
            current_handle = open_component(current_path, True)

        file_path = current_path / parts[-1]
        file_handle = open_component(file_path, False)
        before = _ByHandleInfo()
        if not get_info(wintypes.HANDLE(file_handle), ctypes.byref(before)):
            raise ctypes.WinError(ctypes.get_last_error())
        size = (before.size_high << 32) | before.size_low
        if size > max_bytes:
            raise OSError("Capture file exceeds its size limit.")

        chunks: list[bytes] = []
        total = 0
        while total < size:
            amount = min(1024 * 1024, size - total)
            buffer = ctypes.create_string_buffer(amount)
            read = wintypes.DWORD()
            if not read_file(
                wintypes.HANDLE(file_handle), buffer, amount,
                ctypes.byref(read), None,
            ):
                error = ctypes.get_last_error()
                if error == ERROR_HANDLE_EOF:
                    break
                raise ctypes.WinError(error)
            if read.value == 0:
                break
            chunks.append(buffer.raw[:read.value])
            total += read.value

        extra_buffer = ctypes.create_string_buffer(1)
        extra_read = wintypes.DWORD()
        if not read_file(
            wintypes.HANDLE(file_handle), extra_buffer, 1,
            ctypes.byref(extra_read), None,
        ):
            error = ctypes.get_last_error()
            if error != ERROR_HANDLE_EOF:
                raise ctypes.WinError(error)
        after = _ByHandleInfo()
        if not get_info(wintypes.HANDLE(file_handle), ctypes.byref(after)):
            raise ctypes.WinError(ctypes.get_last_error())
        identity_before = (
            before.volume_serial, before.index_high, before.index_low,
            before.size_high, before.size_low, before.write.high, before.write.low,
        )
        identity_after = (
            after.volume_serial, after.index_high, after.index_low,
            after.size_high, after.size_low, after.write.high, after.write.low,
        )
        if total != size or extra_read.value or identity_before != identity_after:
            raise OSError("Capture file changed while it was being read.")
        return b"".join(chunks)
    finally:
        for handle in reversed(handles):
            close_handle(wintypes.HANDLE(handle))
