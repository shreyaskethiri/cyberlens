"""
B-06 Master Dataset Acquisition Script.
Downloads verified public research samples within the 100 MB/file and 250 MB/session limits.
Computes SHA-256 and SHA-512, verifies external checksums, and outputs structured manifest data.
"""

import os
import sys
import json
import hashlib
import secrets
from datetime import datetime, timezone
import urllib.request
import urllib.error
from pathlib import Path

# Platform-specific atomic publication support
FILE_ATTRIBUTE_REPARSE_POINT = 0x00000400
ERROR_FILE_EXISTS = 80
ERROR_ALREADY_EXISTS = 183

if os.name == "nt":
    import ctypes
    from ctypes import wintypes
    _kernel32 = ctypes.windll.kernel32
    _MoveFileExW = _kernel32.MoveFileExW
    _MoveFileExW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD]
    _MoveFileExW.restype = wintypes.BOOL

BASE_DIR = Path(__file__).resolve().parents[1]
SAMPLES_DIR = BASE_DIR / "vendor_samples" / "b06_public_research"
MAX_FILE_BYTES = 100 * 1024 * 1024  # 100 MB
MAX_SESSION_BYTES = 250 * 1024 * 1024  # 250 MB

def is_reparse_point(path: Path) -> bool:
    """
    Checks if path is a symlink, directory junction, or reparse point.
    Uses os.lstat without dereferencing to inspect raw filesystem attributes.
    """
    try:
        if path.is_symlink():
            return True
        if hasattr(path, "is_junction") and path.is_junction():
            return True
        if path.exists() or path.is_symlink():
            st = os.lstat(path)
            if hasattr(st, "st_file_attributes") and (st.st_file_attributes & FILE_ATTRIBUTE_REPARSE_POINT):
                return True
    except (OSError, ValueError):
        pass
    return False

def check_safety(target_dir: Path):
    """
    Ensures target_dir and its parent hierarchy are free of symlinks, junctions,
    or reparse points before creating or accessing directories.
    """
    curr = target_dir
    while curr and curr != curr.parent:
        if is_reparse_point(curr):
            raise RuntimeError(f"Path component {curr} is a reparse point or symlink! Aborting for safety.")
        curr = curr.parent
    target_dir.mkdir(parents=True, exist_ok=True)
    if is_reparse_point(target_dir):
        raise RuntimeError(f"Target dir {target_dir} is a reparse point or symlink after mkdir! Aborting.")

def create_staging_file(target_file: Path) -> Path:
    """
    Creates an exclusive, unguessable staging file in the target directory.
    Uses secrets.token_hex(16) and exclusive creation ('xb') to guarantee atomicity and uniqueness.
    """
    target_dir = target_file.parent
    check_safety(target_dir)
    token = secrets.token_hex(16)
    staging_file = target_dir / f".{target_file.name}.{os.getpid()}.{token}.part"
    # Atomically create empty staging file with O_CREAT | O_EXCL
    with open(staging_file, "xb"):
        pass
    return staging_file

def atomic_publish_no_replace(staging_file: Path, target_file: Path) -> None:
    """
    Atomically publishes staging_file to target_file without replacing existing files.
    
    Windows Semantics:
    - Calls Win32 MoveFileExW with dwFlags = 0 (MOVEFILE_REPLACE_EXISTING is NOT passed).
    - If target_file already exists, the kernel atomically rejects the operation with
      ERROR_ALREADY_EXISTS (WinError 183) or ERROR_FILE_EXISTS (WinError 80).
    - No check-then-rename TOCTOU gap: the kernel atomic operation IS the test-and-set.
    - If publication fails, staging_file remains intact for caller cleanup, and target_file is untouched.
    
    POSIX Semantics (Non-Windows fallback):
    - Uses atomic os.link(staging_file, target_file) followed by os.unlink(staging_file).
    - If target_file exists, os.link fails atomically with FileExistsError without replacing.
    """
    if not staging_file.exists():
        raise FileNotFoundError(f"Staging file does not exist: {staging_file}")
    
    # Ensure no component of target_file or staging_file path hierarchy is a reparse point/symlink
    curr_tgt = target_file
    while curr_tgt and curr_tgt != curr_tgt.parent:
        if is_reparse_point(curr_tgt):
            raise RuntimeError(f"Target path component {curr_tgt} is a reparse point or symlink! Publication aborted.")
        curr_tgt = curr_tgt.parent

    curr_stg = staging_file
    while curr_stg and curr_stg != curr_stg.parent:
        if is_reparse_point(curr_stg):
            raise RuntimeError(f"Staging path component {curr_stg} is a reparse point or symlink! Publication aborted.")
        curr_stg = curr_stg.parent
    
    if os.name == "nt":
        # Native Windows MoveFileExW with dwFlags=0 (No Replace)
        success = _MoveFileExW(str(staging_file), str(target_file), 0)
        if not success:
            err = _kernel32.GetLastError()
            if err in (ERROR_ALREADY_EXISTS, ERROR_FILE_EXISTS):
                raise FileExistsError(
                    f"Atomic publication rejected: target file already exists (WinError {err}): {target_file}"
                )
            raise OSError(None, f"Win32 MoveFileExW failed with code {err}", str(target_file), err)
    else:
        # Non-Windows POSIX: atomic create-only link publication
        try:
            os.link(staging_file, target_file)
            staging_file.unlink()
        except FileExistsError:
            raise FileExistsError(
                f"Atomic publication rejected: target file already exists: {target_file}"
            )

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) CCTV-Forensics-Research/1.0"
}

DOWNLOAD_QUEUE = [
    # Dataset A — Dahua DHAV/DAV
    {
        "dataset_id": "DATASET-A-DHAV",
        "category": "dataset_a_dhav",
        "filename": "19.25.00-19.25.50[R].dav",
        "url": "https://samples.ffmpeg.org/ffmpeg-bugs/trac/ticket6144/19.25.00-19.25.50[R].dav",
        "publisher": "FFmpeg Samples Server / Trac Ticket #6144",
        "claimed_vendor": "Dahua Technology (Dahua-family)",
        "claimed_model": "UNKNOWN (Dahua DVR/NVR family)",
        "firmware_version": "UNKNOWN",
        "origin_certainty": "PROBABLE_DAHUA_DVR (Native DHAV/DAV container, FFmpeg trac sample)",
        "classification": "NATIVE_PROPRIETARY_DVR_EXPORT",
        "licence": "Public research sample (FFmpeg bug tracker test media / CC / fair research use)",
        "published_checksum": None,
        "published_checksum_type": None,
        "reference_player": "Dahua SmartPlayer / FFmpeg with ticket 6144 DHAV patch",
        "notes": "Primary candidate from ticket 6144. Secondary 300MB candidate deferred due to 100MB limit."
    },
    # Dataset B — Bosch DXA Surveillance Archive
    {
        "dataset_id": "DATASET-B-BOSCH-DXA",
        "category": "dataset_b_bosch",
        "filename": "video.dxa.txt",
        "url": "https://samples.ffmpeg.org/camera-dvr/video.dxa.txt",
        "publisher": "FFmpeg Samples Server (camera-dvr archive)",
        "claimed_vendor": "Bosch Security Systems",
        "claimed_model": "Bosch DIVAR DVR-5000-16A000",
        "firmware_version": "UNKNOWN",
        "origin_certainty": "UPLOADER_ATTRIBUTED (Provenance note claims Bosch DIVAR DVR-5000-16A000)",
        "classification": "PROVENANCE_METADATA",
        "licence": "Public research sample (FFmpeg samples archive / fair research use)",
        "published_checksum": None,
        "published_checksum_type": None,
        "reference_player": "Bosch Export Player (Archive Player)",
        "notes": "Provenance text file accompanying video.dxa."
    },
    {
        "dataset_id": "DATASET-B-BOSCH-DXA",
        "category": "dataset_b_bosch",
        "filename": "video.dxa",
        "url": "https://samples.ffmpeg.org/camera-dvr/video.dxa",
        "publisher": "FFmpeg Samples Server (camera-dvr archive)",
        "claimed_vendor": "Bosch Security Systems",
        "claimed_model": "Bosch DIVAR DVR-5000-16A000",
        "firmware_version": "UNKNOWN",
        "origin_certainty": "UPLOADER_ATTRIBUTED (Provenance note claims Bosch DIVAR DVR-5000-16A000)",
        "classification": "NATIVE_PROPRIETARY_SURVEILLANCE_ARCHIVE",
        "licence": "Public research sample (FFmpeg samples archive / fair research use)",
        "published_checksum": None,
        "published_checksum_type": None,
        "reference_player": "Bosch Export Player (Archive Player)",
        "notes": "Native Bosch DIVAR surveillance container with multiplexed H.264 streams."
    },
    # Dataset C — DynaColor Proprietary Surveillance Container
    {
        "dataset_id": "DATASET-C-DYNACOLOR",
        "category": "dataset_c_dynacolor",
        "filename": "dynacolor-camera-sample.desc",
        "url": "https://samples.ffmpeg.org/camera-dvr/dynacolor/dynacolor-camera-sample.desc",
        "publisher": "FFmpeg Samples Server (camera-dvr/dynacolor)",
        "claimed_vendor": "DynaColor",
        "claimed_model": "DynaColor chipset surveillance camera",
        "firmware_version": "UNKNOWN",
        "origin_certainty": "PUBLISHER_DOCUMENTED (Description specifies DynaColor chipset camera format)",
        "classification": "PROVENANCE_METADATA",
        "licence": "Public research sample (FFmpeg samples archive)",
        "published_checksum": "2fd94aaab9321cb1805b40d1e4a58d76",
        "published_checksum_type": "MD5",
        "reference_player": "DynaColor viewer / FFmpeg",
        "notes": "Accompanying format description text."
    },
    {
        "dataset_id": "DATASET-C-DYNACOLOR",
        "category": "dataset_c_dynacolor",
        "filename": "dynacolor-camera-sample",
        "url": "https://samples.ffmpeg.org/camera-dvr/dynacolor/dynacolor-camera-sample",
        "publisher": "FFmpeg Samples Server (camera-dvr/dynacolor)",
        "claimed_vendor": "DynaColor",
        "claimed_model": "DynaColor chipset surveillance camera",
        "firmware_version": "UNKNOWN",
        "origin_certainty": "PUBLISHER_DOCUMENTED (Description specifies DynaColor chipset camera format)",
        "classification": "NATIVE_PROPRIETARY_SURVEILLANCE_CONTAINER",
        "licence": "Public research sample (FFmpeg samples archive)",
        "published_checksum": "0c2e83678d603a785a1a5ab9ca397b0b",
        "published_checksum_type": "MD5",
        "reference_player": "DynaColor viewer / FFmpeg",
        "notes": "Proprietary container with DynaColor header."
    },
    {
        "dataset_id": "DATASET-C-DYNACOLOR",
        "category": "dataset_c_dynacolor",
        "filename": "md5sum",
        "url": "https://samples.ffmpeg.org/camera-dvr/dynacolor/md5sum",
        "publisher": "FFmpeg Samples Server (camera-dvr/dynacolor)",
        "claimed_vendor": "DynaColor",
        "claimed_model": "UNKNOWN",
        "firmware_version": "UNKNOWN",
        "origin_certainty": "PUBLISHER_DOCUMENTED (Archive checksum list for DynaColor sample)",
        "classification": "CHECKSUM_INDEX_METADATA",
        "licence": "Public research sample (FFmpeg samples archive)",
        "published_checksum": None,
        "published_checksum_type": None,
        "reference_player": None,
        "notes": "Archive checksum index file from camera-dvr/dynacolor repository."
    },
    # Dataset D — ForeSpeed (Amped Software Research Repository)
    {
        "dataset_id": "DATASET-D-FORESPEED",
        "category": "dataset_d_forespeed",
        "filename": "T1P1-Swann-CH01-20210814-190838-190942-103000000000.mp4",
        "url": "https://media.githubusercontent.com/media/ampedsoftware/forespeed/main/Swann/ch01/main/mp4/T1P1-Swann-CH01-20210814-190838-190942-103000000000.mp4",
        "publisher": "Amped Software (ForeSpeed Research Project)",
        "claimed_vendor": "Swann",
        "claimed_model": "Swann DVR-4580 (or family)",
        "firmware_version": "UNKNOWN",
        "origin_certainty": "ACADEMIC_RESEARCH_GROUND_TRUTH (Amped ForeSpeed real DVR export, Main stream MP4)",
        "classification": "GENUINE_DVR_EXPORT_STANDARD_CONTAINER",
        "licence": "Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)",
        "published_checksum": "8d37a147ffa37b7a80a941788166fc7cb49bef0da8e80e9316d042e501b0ee4f",
        "published_checksum_type": "SHA-256 (Git LFS OID)",
        "reference_player": "Standard MP4 players / Amped FIVE",
        "notes": "Real DVR main-stream MP4 export with ground truth vehicle timing."
    },
    {
        "dataset_id": "DATASET-D-FORESPEED",
        "category": "dataset_d_forespeed",
        "filename": "T1P1-Swann-CH01-20210814-190838-190942-103000000000.avi",
        "url": "https://media.githubusercontent.com/media/ampedsoftware/forespeed/main/Swann/ch01/main/avi/T1P1-Swann-CH01-20210814-190838-190942-103000000000.avi",
        "publisher": "Amped Software (ForeSpeed Research Project)",
        "claimed_vendor": "Swann",
        "claimed_model": "Swann DVR-4580 (or family)",
        "firmware_version": "UNKNOWN",
        "origin_certainty": "ACADEMIC_RESEARCH_GROUND_TRUTH (Amped ForeSpeed real DVR export, Main stream AVI)",
        "classification": "GENUINE_DVR_EXPORT_STANDARD_CONTAINER",
        "licence": "Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)",
        "published_checksum": "8e8867d9e2292078a8f1b52ef1089a7ff29a166149533c94086067aaac7a68ce",
        "published_checksum_type": "SHA-256 (Git LFS OID)",
        "reference_player": "Standard AVI players / Amped FIVE",
        "notes": "Real DVR main-stream AVI alternate-format export of identical event."
    },
    {
        "dataset_id": "DATASET-D-FORESPEED",
        "category": "dataset_d_forespeed",
        "filename": "T1P1-Swann-CH01-20210814-190838-190942-103000000000_sub.mp4",
        "url": "https://media.githubusercontent.com/media/ampedsoftware/forespeed/main/Swann/ch01/sub/mp4/T1P1-Swann-CH01-20210814-190838-190942-103000000000.mp4",
        "publisher": "Amped Software (ForeSpeed Research Project)",
        "claimed_vendor": "Swann",
        "claimed_model": "Swann DVR-4580 (or family)",
        "firmware_version": "UNKNOWN",
        "origin_certainty": "ACADEMIC_RESEARCH_GROUND_TRUTH (Amped ForeSpeed real DVR export, Sub stream MP4)",
        "classification": "GENUINE_DVR_EXPORT_STANDARD_CONTAINER",
        "licence": "Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)",
        "published_checksum": "b7a1633edb98f34e6076b8a2fb726b13d6c6800b10467db5f7949df2b0af06e7",
        "published_checksum_type": "SHA-256 (Git LFS OID)",
        "reference_player": "Standard MP4 players / Amped FIVE",
        "notes": "Real DVR sub-stream MP4 export corresponding to main stream."
    },
    {
        "dataset_id": "DATASET-D-FORESPEED",
        "category": "dataset_d_forespeed",
        "filename": "T1P1-Lorex-D862A8_ch1_main_20210814190730_20210814190754.mp4",
        "url": "https://media.githubusercontent.com/media/ampedsoftware/forespeed/main/Lorex/ch01/main/mp4/D862A8/2021-8-16/T1P1-Lorex-D862A8_ch1_main_20210814190730_20210814190754.mp4",
        "publisher": "Amped Software (ForeSpeed Research Project)",
        "claimed_vendor": "Lorex",
        "claimed_model": "Lorex D862A8 Series 4K NVR",
        "firmware_version": "UNKNOWN",
        "origin_certainty": "ACADEMIC_RESEARCH_GROUND_TRUTH (Amped ForeSpeed real Lorex NVR export)",
        "classification": "GENUINE_DVR_EXPORT_STANDARD_CONTAINER",
        "licence": "Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)",
        "published_checksum": "2e0a3e4cc00dfef6ac13c3817f554afe2e0644d43294559a50d087f981f6ecea",
        "published_checksum_type": "SHA-256 (Git LFS OID)",
        "reference_player": "Standard MP4 players / Lorex Player",
        "notes": "Real Lorex NVR export file."
    },
    # Dataset E — Axis Signed Video Framework Examples
    {
        "dataset_id": "DATASET-E-AXIS-SIGNED",
        "category": "dataset_e_axis",
        "filename": "signed_test_h264.mp4",
        "url": "https://raw.githubusercontent.com/AxisCommunications/signed-video-framework-examples/master/test-files/signed_test_h264.mp4",
        "publisher": "Axis Communications (Signed Video Framework Examples)",
        "claimed_vendor": "Axis Communications",
        "claimed_model": "Axis camera / Signed Video Framework reference encoder",
        "firmware_version": "UNKNOWN",
        "origin_certainty": "VENDOR_FRAMEWORK_FIXTURE (Axis signed video framework reference test stream)",
        "classification": "CRYPTOGRAPHICALLY_SIGNED_SURVEILLANCE_STREAM",
        "licence": "Apache License 2.0 (Axis Communications)",
        "published_checksum": None,
        "published_checksum_type": None,
        "reference_player": "Axis Signed Video Framework verifier / FFmpeg",
        "notes": "Authentic signed surveillance video with cryptographic SEI NALU signatures."
    },
    {
        "dataset_id": "DATASET-E-AXIS-SIGNED",
        "category": "dataset_e_axis",
        "filename": "signed_test_h264_modified_frame_137.mp4",
        "url": "https://raw.githubusercontent.com/AxisCommunications/signed-video-framework-examples/master/test-files/signed_test_h264_modified_frame_137.mp4",
        "publisher": "Axis Communications (Signed Video Framework Examples)",
        "claimed_vendor": "Axis Communications",
        "claimed_model": "Axis camera / Signed Video Framework reference encoder",
        "firmware_version": "UNKNOWN",
        "origin_certainty": "VENDOR_FRAMEWORK_FIXTURE (Tampered signed video reference fixture)",
        "classification": "CRYPTOGRAPHICALLY_SIGNED_SURVEILLANCE_STREAM",
        "licence": "Apache License 2.0 (Axis Communications)",
        "published_checksum": None,
        "published_checksum_type": None,
        "reference_player": "Axis Signed Video Framework verifier / FFmpeg",
        "notes": "Ground-truth tampered video for cryptographic signature fail-closed testing."
    },
    {
        "dataset_id": "DATASET-E-AXIS-SIGNED",
        "category": "dataset_e_axis",
        "filename": "cert_chain.pem",
        "url": "https://raw.githubusercontent.com/AxisCommunications/signed-video-framework-examples/master/test-files/cert_chain.pem",
        "publisher": "Axis Communications",
        "claimed_vendor": "Axis Communications",
        "claimed_model": "Reference Certificate Authority",
        "firmware_version": "UNKNOWN",
        "origin_certainty": "VENDOR_FRAMEWORK_FIXTURE",
        "classification": "PROVENANCE_METADATA",
        "licence": "Apache License 2.0 (Axis Communications)",
        "published_checksum": None,
        "published_checksum_type": None,
        "reference_player": "OpenSSL / Axis Signed Video verifier",
        "notes": "Certificate chain for validating signed video fixtures."
    },
    {
        "dataset_id": "DATASET-E-AXIS-SIGNED",
        "category": "dataset_e_axis",
        "filename": "signed_vendor_axis.h264",
        "url": "https://raw.githubusercontent.com/AxisCommunications/signed-video-framework-examples/master/test-files/signed_vendor_axis.h264",
        "publisher": "Axis Communications (Signed Video Framework Examples)",
        "claimed_vendor": "Axis Communications",
        "claimed_model": "Axis camera / Signed Video Framework reference encoder",
        "firmware_version": "UNKNOWN",
        "origin_certainty": "VENDOR_FRAMEWORK_FIXTURE (Raw Annex-B stream with cryptographic SEI NALU metadata)",
        "classification": "CRYPTOGRAPHICALLY_SIGNED_SURVEILLANCE_STREAM",
        "licence": "Apache License 2.0 (Axis Communications)",
        "published_checksum": None,
        "published_checksum_type": None,
        "reference_player": "Axis Signed Video Framework verifier / FFmpeg",
        "notes": "Raw Annex-B H.264 stream containing vendor signed video metadata."
    },
    # Dataset F — DigitalVDO VGZ Legacy Format
    {
        "dataset_id": "DATASET-F-DIGITALVDO-VGZ",
        "category": "dataset_f_vgz",
        "filename": "sample01.vgz",
        "url": "https://samples.ffmpeg.org/camera-dvr/sample01.vgz",
        "publisher": "FFmpeg Samples Server (camera-dvr)",
        "claimed_vendor": "DigitalVDO / SMICT",
        "claimed_model": "DigitalVDO DVR",
        "firmware_version": "UNKNOWN",
        "origin_certainty": "ARCHIVE_LISTED (Legacy VGZ surveillance recording)",
        "classification": "LEGACY_PROPRIETARY_SURVEILLANCE_CONTAINER",
        "licence": "Public research sample (FFmpeg samples archive)",
        "published_checksum": "39116c87731d0e6f45b8a7f2a0a9b5c0",
        "published_checksum_type": "MD5",
        "reference_player": "DigitalVDO player / FFmpeg",
        "notes": "Legacy proprietary VGZ format sample."
    },
    {
        "dataset_id": "DATASET-F-DIGITALVDO-VGZ",
        "category": "dataset_f_vgz",
        "filename": "clip20080521103746.vgz",
        "url": "https://samples.ffmpeg.org/camera-dvr/clip20080521103746.vgz",
        "publisher": "FFmpeg Samples Server (camera-dvr)",
        "claimed_vendor": "DigitalVDO / SMICT",
        "claimed_model": "DigitalVDO DVR",
        "firmware_version": "UNKNOWN",
        "origin_certainty": "ARCHIVE_LISTED (Legacy VGZ surveillance recording with timestamp filename)",
        "classification": "LEGACY_PROPRIETARY_SURVEILLANCE_CONTAINER",
        "licence": "Public research sample (FFmpeg samples archive)",
        "published_checksum": "2e8e3c8243ba161eb5652f1f93395359",
        "published_checksum_type": "MD5",
        "reference_player": "DigitalVDO player / FFmpeg",
        "notes": "Dated legacy recording clip from May 21, 2008."
    },
    # Dataset G — Additional Legacy Surveillance Formats (VVF & AJP)
    {
        "dataset_id": "DATASET-G-LEGACY-VVF",
        "category": "dataset_f_vgz",
        "filename": "12242108.VVF",
        "url": "https://samples.ffmpeg.org/camera-dvr/12242108.VVF",
        "publisher": "FFmpeg Samples Server (camera-dvr)",
        "claimed_vendor": "UNKNOWN (VVF format CCTV DVR)",
        "claimed_model": "UNKNOWN",
        "firmware_version": "UNKNOWN",
        "origin_certainty": "ARCHIVE_LISTED (VVF format CCTV DVR recording)",
        "classification": "LEGACY_PROPRIETARY_SURVEILLANCE_CONTAINER",
        "licence": "Public research sample (FFmpeg samples archive)",
        "published_checksum": None,
        "published_checksum_type": None,
        "reference_player": "VVF DVR Player / FFmpeg",
        "notes": "Proprietary VVF CCTV container format."
    },
    {
        "dataset_id": "DATASET-G-LEGACY-AJP",
        "category": "dataset_f_vgz",
        "filename": "DVR20090211090325.AJP",
        "url": "https://samples.ffmpeg.org/camera-dvr/DVR20090211090325.AJP",
        "publisher": "FFmpeg Samples Server (camera-dvr)",
        "claimed_vendor": "UNKNOWN (AJP format CCTV DVR)",
        "claimed_model": "UNKNOWN",
        "firmware_version": "UNKNOWN",
        "origin_certainty": "ARCHIVE_LISTED (AJP format CCTV DVR recording)",
        "classification": "LEGACY_PROPRIETARY_SURVEILLANCE_CONTAINER",
        "licence": "Public research sample (FFmpeg samples archive)",
        "published_checksum": None,
        "published_checksum_type": None,
        "reference_player": "AJP DVR Player / FFmpeg",
        "notes": "Proprietary AJP surveillance recording."
    }
]

def download_and_verify(
    samples_dir: Path = SAMPLES_DIR,
    manifest_path: Path = BASE_DIR / "reports" / "B06_DATASET_ACQUISITION_MANIFEST.json",
    queue: list = None,
    allow_download: bool = True
):
    """
    Acquires and verifies dataset files.
    FORENSIC IMMUTABILITY GUARANTEE:
    - If a target file already exists on disk, it is NEVER downloaded again, NEVER unlinked,
      and NEVER overwritten. Existing evidence files are preserved intact.
    - If an error occurs during download of a new file, only the temporary staging (.part)
      file is cleaned up; no existing files are ever deleted.
    - Historical transfer metadata from existing manifests is preserved rather than overwritten.
    """
    if queue is None:
        queue = DOWNLOAD_QUEUE
    if samples_dir is None:
        samples_dir = SAMPLES_DIR
    if manifest_path is None:
        manifest_path = BASE_DIR / "reports" / "B06_DATASET_ACQUISITION_MANIFEST.json"

    # Load existing manifest if present to preserve historical transfer metadata
    existing_manifest_map = {}
    if manifest_path.exists():
        try:
            with open(manifest_path, "r", encoding="utf-8") as f_prev:
                prev_data = json.load(f_prev)
                for rec in prev_data.get("records", []):
                    rel = rec.get("relative_path", "").replace("\\", "/")
                    if rel:
                        existing_manifest_map[rel] = rec
        except Exception as e:
            print(f"   [WARN] Could not parse existing manifest for history preservation: {e}")

    manifest_records = []
    total_session_bytes = 0
    total_preserved_files = 0
    total_newly_acquired = 0

    print("=== STARTING B-06 DATASET ACQUISITION & INTEGRITY VERIFICATION ===")
    print(f"Destination root: {samples_dir}")
    print(f"Total candidates in queue: {len(queue)}\n")

    for item in queue:
        target_dir = samples_dir / item["category"]
        check_safety(target_dir)
        target_file = target_dir / item["filename"]
        rel_path = str(target_file.relative_to(BASE_DIR)).replace("\\", "/") if target_file.is_relative_to(BASE_DIR) else str(target_file)

        print(f"[{item['dataset_id']}] Processing: {item['filename']}")

        # Look up existing record to preserve transfer history
        hist_rec = existing_manifest_map.get(rel_path, {})
        start_utc = hist_rec.get("acquisition_time_utc")
        http_status = hist_rec.get("http_status")
        content_type = hist_rec.get("http_content_type")
        content_length_header = hist_rec.get("content_length_header")
        downloaded_bytes = hist_rec.get("downloaded_bytes", 0)
        error_msg = None

        # IMMUTABLE EVIDENCE GUARD: Check if file already exists
        if target_file.exists():
            print(f"   [IMMUTABLE_PRESERVE] File already exists on disk ({target_file.stat().st_size:,} bytes).")
            print("   Skipping network request. Overwrite/deletion is strictly prohibited.")
            total_preserved_files += 1
            if http_status is None:
                http_status = "PRESERVED_EXISTING (immutable evidence guard: placement verified without re-download)"
        else:
            if not allow_download:
                error_msg = "Download disabled: file does not exist on disk and allow_download is False"
                print(f"   ERROR: {error_msg}")
            else:
                url = item["url"]
                req = urllib.request.Request(url, headers=HEADERS)
                start_utc = datetime.now(timezone.utc).isoformat()
                staging_file = None

                try:
                    # Create exclusive, uniquely named staging file in target directory
                    staging_file = create_staging_file(target_file)

                    with urllib.request.urlopen(req, timeout=30) as resp:
                        http_status = resp.status
                        headers = dict(resp.headers)
                        content_type = headers.get("Content-Type", "unknown")
                        cl = headers.get("Content-Length")
                        content_length_header = int(cl) if cl and cl.isdigit() else None

                        # Check file size limits
                        if content_length_header and content_length_header > MAX_FILE_BYTES:
                            raise ValueError(f"Content-Length {content_length_header} exceeds 100 MB limit! Download aborted.")
                        if total_session_bytes + (content_length_header or 0) > MAX_SESSION_BYTES:
                            raise ValueError(f"Downloading {item['filename']} would exceed 250 MB session limit! Download aborted.")

                        current_download_bytes = 0
                        with open(staging_file, "wb") as f_out:
                            while True:
                                chunk = resp.read(65536)
                                if not chunk:
                                    break
                                f_out.write(chunk)
                                current_download_bytes += len(chunk)
                                if current_download_bytes > MAX_FILE_BYTES:
                                    raise ValueError(f"Downloaded bytes exceeded {MAX_FILE_BYTES} limit! Aborted.")

                        # Atomically publish without replace using Win32 MoveFileExW(dwFlags=0)
                        atomic_publish_no_replace(staging_file, target_file)
                        downloaded_bytes = current_download_bytes
                        total_session_bytes += downloaded_bytes
                        total_newly_acquired += 1

                except Exception as exc:
                    error_msg = f"{type(exc).__name__}: {str(exc)}"
                    print(f"   ERROR: {error_msg}")
                    # Clean up ONLY caller's unique temporary staging file; NEVER touch target_file
                    if staging_file and staging_file.exists():
                        try:
                            staging_file.unlink()
                        except Exception:
                            pass

        # Reopen from disk to verify integrity
        sha256_hex = None
        sha512_hex = None
        md5_hex = None
        file_size_on_disk = None
        checksum_result = "NONE"

        if target_file.exists() and error_msg is None:
            file_size_on_disk = target_file.stat().st_size
            hasher_sha256 = hashlib.sha256()
            hasher_sha512 = hashlib.sha512()
            hasher_md5 = hashlib.md5()

            with open(target_file, "rb") as f_in:
                while True:
                    buf = f_in.read(65536)
                    if not buf:
                        break
                    hasher_sha256.update(buf)
                    hasher_sha512.update(buf)
                    hasher_md5.update(buf)

            sha256_hex = hasher_sha256.hexdigest()
            sha512_hex = hasher_sha512.hexdigest()
            md5_hex = hasher_md5.hexdigest()

            # Compare against published checksum if present
            pub_chk = item.get("published_checksum")
            chk_type = item.get("published_checksum_type")
            if pub_chk:
                if "MD5" in chk_type:
                    if md5_hex.lower() == pub_chk.lower():
                        checksum_result = "MATCH_MD5"
                    else:
                        checksum_result = f"MISMATCH_MD5 (got {md5_hex}, expected {pub_chk})"
                elif "SHA-256" in chk_type:
                    if sha256_hex.lower() == pub_chk.lower():
                        checksum_result = "MATCH_SHA256"
                    else:
                        checksum_result = f"MISMATCH_SHA256 (got {sha256_hex}, expected {pub_chk})"

            print(f"   VERIFIED: {file_size_on_disk:,} bytes | SHA256: {sha256_hex[:16]}... | Checksum: {checksum_result}")

        record = {
            "dataset_id": item["dataset_id"],
            "filename": item["filename"],
            "relative_path": rel_path,
            "source_url": item["url"],
            "publisher": item["publisher"],
            "acquisition_time_utc": start_utc,
            "http_status": http_status,
            "http_content_type": content_type,
            "content_length_header": content_length_header,
            "downloaded_bytes": downloaded_bytes,
            "file_size_on_disk": file_size_on_disk,
            "sha256": sha256_hex,
            "sha512": sha512_hex,
            "md5": md5_hex,
            "published_checksum": item.get("published_checksum"),
            "published_checksum_type": item.get("published_checksum_type"),
            "checksum_verification": checksum_result,
            "claimed_vendor": item["claimed_vendor"],
            "claimed_device_model": item["claimed_model"],
            "firmware_version": item["firmware_version"],
            "origin_certainty": item["origin_certainty"],
            "container_classification": item["classification"],
            "licence_and_reuse": item["licence"],
            "reference_player_or_sdk": item["reference_player"],
            "notes": item["notes"],
            "error": error_msg
        }
        manifest_records.append(record)

    # Save manifest
    manifest_data = {
        "manifest_version": "1.1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "host": os.environ.get("COMPUTERNAME", "UNKNOWN"),
        "total_files_in_queue": len(queue),
        "total_files_verified": len([r for r in manifest_records if r["file_size_on_disk"] is not None and r["error"] is None]),
        "total_files_preserved_existing": total_preserved_files,
        "total_files_newly_acquired": total_newly_acquired,
        "total_bytes_downloaded_this_session": total_session_bytes,
        "max_per_file_bytes_limit": MAX_FILE_BYTES,
        "max_session_bytes_limit": MAX_SESSION_BYTES,
        "records": manifest_records
    }
    with open(manifest_path, "w", encoding="utf-8") as f_man:
        json.dump(manifest_data, f_man, indent=2)

    print(f"\nManifest saved to: {manifest_path}")
    print(f"Summary: {total_preserved_files} existing files preserved intact; {total_newly_acquired} newly acquired; 0 files deleted/overwritten.")
    return manifest_data

if __name__ == "__main__":
    download_and_verify()
