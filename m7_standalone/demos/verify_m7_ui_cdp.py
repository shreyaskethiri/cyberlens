"""Headless Chrome CDP live UI verification & screenshot capture for M7 (isolated temp profile)."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
import subprocess
import tempfile
import time
import urllib.request
import websockets

REPO_ROOT = Path(__file__).resolve().parents[2]
SHOT_DIR = REPO_ROOT / "reports" / "m7_ui_screenshots"
CHROME_EXE = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")


async def cdp_verify(base_url: str = "http://127.0.0.1:8777") -> dict:
    SHOT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_profile = tempfile.mkdtemp(prefix="m7_chrome_cdp_")
    port = 9247
    proc = subprocess.Popen(
        [
            str(CHROME_EXE),
            "--headless=new",
            f"--remote-debugging-port={port}",
            f"--user-data-dir={tmp_profile}",
            "--window-size=1600,1040",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-gpu",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        ws_url = None
        for _ in range(40):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=1.0) as resp:
                    tabs = json.loads(resp.read().decode("utf-8"))
                page_tabs = [t for t in tabs if t.get("type") == "page"]
                if page_tabs:
                    ws_url = page_tabs[0]["webSocketDebuggerUrl"]
                    break
            except Exception:
                await asyncio.sleep(0.25)
        if not ws_url:
            raise RuntimeError("Could not connect to ephemeral headless Chrome CDP port")

        msg_id = 0
        console_errors = []
        exceptions = []

        async with websockets.connect(ws_url, max_size=50 * 1024 * 1024) as ws:
            async def call(method: str, params: dict | None = None):
                nonlocal msg_id
                msg_id += 1
                cid = msg_id
                await ws.send(json.dumps({"id": cid, "method": method, "params": params or {}}))
                while True:
                    raw = await ws.recv()
                    data = json.loads(raw)
                    if data.get("id") == cid:
                        if "error" in data:
                            raise RuntimeError(f"CDP {method} error: {data['error']}")
                        return data.get("result", {})
                    evt_m = data.get("method")
                    if evt_m == "Runtime.exceptionThrown":
                        exceptions.append(data.get("params", {}))
                    elif evt_m == "Runtime.consoleAPICalled" and data.get("params", {}).get("type") == "error":
                        console_errors.append(data.get("params", {}))

            async def eval_js(expr: str):
                r = await call("Runtime.evaluate", {"expression": expr, "returnByValue": True, "awaitPromise": True})
                return r.get("result", {}).get("value")

            async def snap(name: str):
                res = await call("Page.captureScreenshot", {"format": "png"})
                out = SHOT_DIR / f"{name}.png"
                out.write_bytes(base64.b64decode(res["data"]))
                return str(out)

            await call("Page.enable")
            await call("Runtime.enable")
            await call("Emulation.setDeviceMetricsOverride", {"width": 1600, "height": 1020, "deviceScaleFactor": 1, "mobile": False})
            await call("Page.navigate", {"url": base_url})

            # Wait until root renders sample select options
            for _ in range(40):
                ready = await eval_js("document.querySelectorAll('select option').length")
                if (ready or 0) >= 2:
                    break
                await asyncio.sleep(0.25)
            await asyncio.sleep(0.5)
            shot_init = await snap("01_quick_initial")

            # 1. Select Lorex sample video in Quick Detection & wait for frame image to load
            picked = await eval_js("""
            (() => {
              const sel = document.querySelector('select');
              const opt = [...sel.options].find(o => o.value.includes('Lorex'));
              if (!opt) return null;
              const setter = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value').set;
              setter.call(sel, opt.value);
              sel.dispatchEvent(new Event('change', { bubbles: true }));
              return opt.textContent;
            })()
            """)
            for _ in range(40):
                has_img = await eval_js("Boolean(document.querySelector('img[alt^=\"Frame \"]')?.complete && document.querySelector('img[alt^=\"Frame \"]')?.naturalWidth > 0)")
                if has_img:
                    break
                await asyncio.sleep(0.3)
            await asyncio.sleep(0.4)

            # 2. Click "Preview Current Frame"
            await eval_js("""
            (() => {
              const btn = [...document.querySelectorAll('button')].find(b => b.textContent.includes('Preview Current Frame'));
              btn?.click();
            })()
            """)
            for _ in range(40):
                done = await eval_js("""
                (() => {
                  const text = document.body.innerText;
                  return !text.includes('Detecting Frame') && text.includes('Frame Dets:');
                })()
                """)
                if done:
                    break
                await asyncio.sleep(0.3)
            await asyncio.sleep(0.4)
            shot_quick_det = await snap("02_quick_frame_detected")
            quick_det_badge = await eval_js("[...document.querySelectorAll('.ds-badge')].find(x => x.textContent.includes('Frame Dets:'))?.textContent")

            # 3. Set Start=115, End=124 and click "Process Video Range"
            await eval_js("""
            (() => {
              const nums = [...document.querySelectorAll('input[type=\"number\"]')];
              const setN = (el, val) => {
                const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
                setter.call(el, String(val));
                el.dispatchEvent(new Event('change', { bubbles: true }));
              };
              if (nums.length >= 2) { setN(nums[0], 115); setN(nums[1], 124); }
              const btn = [...document.querySelectorAll('button')].find(b => b.textContent.includes('Process Video Range'));
              btn?.click();
            })()
            """)
            for _ in range(120):
                st = await eval_js("document.body.innerText.includes('COMPLETED')")
                if st:
                    break
                await asyncio.sleep(0.5)
            await asyncio.sleep(0.6)
            shot_quick_track = await snap("03_quick_video_tracked")

            # Open Export dialog
            await eval_js("[...document.querySelectorAll('button')].find(b => b.textContent.includes('Export'))?.click()")
            await asyncio.sleep(0.4)
            shot_export = await snap("04_export_dialog")
            await eval_js("[...document.querySelectorAll('button')].find(b => b.textContent.trim() === 'Close')?.click()")
            await asyncio.sleep(0.25)

            # 4. Switch to Professional Workspace
            await eval_js("[...document.querySelectorAll('[role=\"tab\"]')].find(b => b.textContent.includes('Professional'))?.click()")
            await asyncio.sleep(0.6)
            shot_pro = await snap("05_professional_workspace")

            # 5. Switch to Forensic Lab Workspace
            await eval_js("[...document.querySelectorAll('[role=\"tab\"]')].find(b => b.textContent.includes('Forensic Lab'))?.click()")
            await asyncio.sleep(0.6)
            shot_forensic = await snap("06_forensic_lab")

            body_text = await eval_js("document.body.innerText.slice(0, 2000)")
            return {
                "picked_sample": picked,
                "quick_det_badge": quick_det_badge,
                "console_errors": len(console_errors),
                "exceptions": len(exceptions),
                "screenshots": [shot_init, shot_quick_det, shot_quick_track, shot_export, shot_pro, shot_forensic],
                "forensic_text_excerpt": body_text[:600],
            }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    res = asyncio.run(cdp_verify())
    print(json.dumps(res, indent=2))
