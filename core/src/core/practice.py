"""Practice mode: capture frames from a local camera via ffmpeg subprocess."""

from __future__ import annotations

import asyncio
import io
import platform
import re
import shutil
from pathlib import Path
from datetime import datetime, timezone
from typing import AsyncIterator

from PIL import Image

from core.frame import Frame


def _detect_ffmpeg() -> str:
    """Find usable ffmpeg binary, preferring system install over imageio-ffmpeg."""
    path = shutil.which("ffmpeg")
    if path:
        return path
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    raise FileNotFoundError(
        "ffmpeg not found. Install it:\n"
        "  Linux:  sudo apt install ffmpeg\n"
        "  macOS:  brew install ffmpeg\n"
        "  Windows: winget install ffmpeg"
    )


def _build_capture_cmd(ffmpeg: str, camera_index: int) -> list[str]:
    """Build a platform-appropriate ffmpeg command for single-frame capture."""
    system = platform.system()

    if system == "Linux":
        input_fmt = ["-f", "v4l2"]
        device = _linux_video_device(camera_index)
    elif system == "Darwin":
        input_fmt = ["-f", "avfoundation", "-framerate", "30"]
        device = _avfoundation_input(ffmpeg, camera_index)
    elif system == "Windows":
        input_fmt = ["-f", "dshow"]
        device = _dshow_input(ffmpeg, camera_index)
    else:
        raise OSError(f"Unsupported platform for camera capture: {system}")

    return [
        ffmpeg,
        "-hide_banner", "-loglevel", "error",
        *input_fmt,
        "-i", device,
        "-vframes", "1",
        "-an",
        "-f", "image2pipe",
        "-vcodec", "png",
        "pipe:1",
    ]


async def _capture_one_frame(cmd: list[str]) -> Image.Image:
    """Run ffmpeg once to grab a single frame, return as PIL Image."""
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=10)

    if proc.returncode != 0:
        err = stderr.decode(errors="replace").strip()
        raise RuntimeError(f"ffmpeg capture failed (exit {proc.returncode}): {err}")

    if not stdout:
        raise RuntimeError("ffmpeg returned no data")

    try:
        with Image.open(io.BytesIO(stdout)) as image:
            return image.convert("RGB")
    except Exception as exc:
        raise RuntimeError("ffmpeg returned an unreadable image") from exc


def _linux_video_device(camera_index: int) -> str:
    devices = sorted(
        (path for path in Path("/dev").glob("video*") if path.name[5:].isdigit()),
        key=lambda path: int(path.name[5:]),
    )
    if 0 <= camera_index < len(devices):
        return str(devices[camera_index])
    return f"/dev/video{camera_index}"


def _avfoundation_input(ffmpeg: str, camera_index: int) -> str:
    devices = _list_avfoundation_devices(ffmpeg)
    if 0 <= camera_index < len(devices):
        return f"{devices[camera_index]}:none"
    return f"{camera_index}:none"


def _dshow_input(ffmpeg: str, camera_index: int) -> str:
    devices = _list_dshow_devices(ffmpeg)
    if not devices:
        raise RuntimeError(
            "No Windows camera devices were found via FFmpeg DirectShow. "
            "Check Camera privacy settings and whether another app is using the webcam."
        )
    if camera_index < 0 or camera_index >= len(devices):
        raise RuntimeError(
            f"Camera index {camera_index} is out of range for Windows. "
            f"Available cameras: {', '.join(devices)}"
        )
    return f"video={devices[camera_index]}"


def _list_avfoundation_devices(ffmpeg: str) -> list[str]:
    result = _run_ffmpeg_sync(
        ffmpeg,
        "-hide_banner",
        "-f",
        "avfoundation",
        "-list_devices",
        "true",
        "-i",
        "",
    )
    devices: list[str] = []
    in_video_section = False

    for raw_line in result.stderr.splitlines():
        line = raw_line.strip()
        if "AVFoundation video devices" in line:
            in_video_section = True
            continue
        if "AVFoundation audio devices" in line:
            break
        if not in_video_section:
            continue
        match = re.search(r"\[(\d+)\]\s+(.+)$", line)
        if match:
            devices.append(match.group(1))

    return devices


def _list_dshow_devices(ffmpeg: str) -> list[str]:
    result = _run_ffmpeg_sync(
        ffmpeg,
        "-hide_banner",
        "-list_devices",
        "true",
        "-f",
        "dshow",
        "-i",
        "dummy",
    )
    devices: list[str] = []
    in_video_section = False

    for raw_line in result.stderr.splitlines():
        line = raw_line.strip()
        if "DirectShow video devices" in line:
            in_video_section = True
            continue
        if "DirectShow audio devices" in line:
            break
        if not in_video_section:
            continue
        if "Alternative name" in line:
            continue
        match = re.search(r'"([^"]+)"', line)
        if match:
            devices.append(match.group(1))

    return devices


def _run_ffmpeg_sync(ffmpeg: str, *args: str):
    import subprocess

    return subprocess.run(
        [ffmpeg, *args],
        capture_output=True,
        text=True,
        check=False,
    )


async def start_practice(
    camera_index: int = 0,
    fps: int = 1,
) -> AsyncIterator[Frame]:
    """Yield frames from the local camera at the given FPS.

    Args:
        camera_index: Which camera device to use (default 0).
        fps: Frames per second to sample (default 1).

    Yields:
        Frame objects with a PIL Image and timestamp.
    """
    interval = 1.0 / fps

    print(f"[practice] Opening camera {camera_index}...")
    print(f"[practice] Sampling at {fps} FPS. Press Ctrl+C to stop.\n")

    try:
        ffmpeg = _detect_ffmpeg()
    except FileNotFoundError as exc:
        print(f"[!] {exc}")
        return
    except Exception as exc:
        print(f"[!] Could not initialize ffmpeg: {exc}")
        return

    try:
        cmd = _build_capture_cmd(ffmpeg, camera_index)
    except Exception as exc:
        print(f"[!] Could not configure camera {camera_index}: {exc}")
        return

    try:
        test_frame = await _capture_one_frame(cmd)
        print(f"[practice] Camera {camera_index} ready "
              f"({test_frame.size[0]}x{test_frame.size[1]}).\n")
    except Exception as exc:
        print(f"[!] Could not capture from camera {camera_index}: {exc}")
        return

    while True:
        try:
            image = await _capture_one_frame(cmd)

            yield Frame(
                image=image,
                timestamp=datetime.now(timezone.utc),
            )

            await asyncio.sleep(interval)

        except KeyboardInterrupt:
            print("\n[practice] Stopped.")
            break
        except Exception as exc:
            print(f"[practice] Error capturing frame: {exc}")
            break
