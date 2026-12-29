"""Headless Chrome CDP live UI verification & screenshot capture for M8 ALPR (port 8778)."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
import subprocess
import tempfile
import urllib.request
import websockets

REPO_ROOT = Path(__file__).resolve().parents[2]
SHOT_DIR = REPO_ROOT / "reports" / "m8_ui_screenshots"
CHROME_EXE = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")


async def cdp_verify(base_url: str = "http://127.0.0.1:8778") -> dict:
    SHOT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_profile = tempfile.mkdtemp(prefix="m8_chrome_cdp_")
    port = 9248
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
            raise RuntimeError("Could not connect to headless Chrome CDP port")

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

            for _ in range(40):
                ready = await eval_js("document.querySelectorAll('select option').length")
                if (ready or 0) >= 2:
                    break
                await asyncio.sleep(0.25)
            await asyncio.sleep(0.5)
            shot_init = await snap("01_quick_initial")

            # 1. Select `demo_indian_plates_h264.mp4` sample in Quick Recognition
            picked = await eval_js("""
            (() => {
              const sel = document.querySelector('select');
              const opt = [...sel.options].find(o => o.value.includes('demo_indian_plates')) || sel.options[1];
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

            # 2. Click "Recognize Current Frame"
            await eval_js("[...document.querySelectorAll('button')].find(b => b.textContent.includes('Recognize Current Frame'))?.click()")
            for _ in range(60):
                done = await eval_js("Boolean(document.body.innerText.includes('Unconstrained Raw OCR'))")
                if done:
                    break
                await asyncio.sleep(0.4)
            await asyncio.sleep(0.5)
            shot_frame = await snap("02_quick_frame_recognized")

            # 3. Set Start=0, End=5 and run Video Burst
            await eval_js("""
            (() => {
              const nums = [...document.querySelectorAll('input[type=\"number\"]')];
              const setN = (el, val) => {
                const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
                setter.call(el, String(val));
                el.dispatchEvent(new Event('change', { bubbles: true }));
              };
              if (nums.length >= 2) { setN(nums[0], 0); setN(nums[1], 5); }
              [...document.querySelectorAll('button')].find(b => b.textContent.includes('Process Video Burst'))?.click();
            })()
            """)
            for _ in range(120):
                st = await eval_js("document.body.innerText.includes('COMPLETED')")
                if st:
                    break
                await asyncio.sleep(0.5)
            await asyncio.sleep(0.6)
            shot_burst = await snap("03_quick_multiframe_burst")

            # Open Export Dialog
            await eval_js("[...document.querySelectorAll('button')].find(b => b.textContent.includes('Export'))?.click()")
            await asyncio.sleep(0.4)
            shot_export = await snap("04_export_dialog")
            await eval_js("[...document.querySelectorAll('button')].find(b => b.textContent.trim() === 'Close')?.click()")
            await asyncio.sleep(0.25)

            # 4. Professional Workspace
            await eval_js("[...document.querySelectorAll('[role=\"tab\"]')].find(b => b.textContent.includes('Professional'))?.click()")
            await asyncio.sleep(0.6)
            shot_pro = await snap("05_professional_workspace")

            # 5. Forensic Lab Workspace
            await eval_js("[...document.querySelectorAll('[role=\"tab\"]')].find(b => b.textContent.includes('Forensic Lab'))?.click()")
            await asyncio.sleep(0.6)
            shot_forensic = await snap("06_forensic_lab")

            body_text = await eval_js("document.body.innerText.slice(0, 2000)")
            return {
                "picked_sample": picked,
                "console_errors": len(console_errors),
                "exceptions": len(exceptions),
                "screenshots": [shot_init, shot_frame, shot_burst, shot_export, shot_pro, shot_forensic],
                "forensic_text_excerpt": body_text[:700],
            }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    print(json.dumps(asyncio.run(cdp_verify()), indent=2))
