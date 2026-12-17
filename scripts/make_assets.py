#!/usr/bin/env python3
"""产出投稿素材：封面图 + 三张系统截图（全部来自真实 Chromium 渲染的真实站点）。"""
import glob
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
SHOTS = ROOT / "assets" / "screens"
SITE = "http://127.0.0.1:8099/"
DEMO = sorted(Path("/tmp/demo").glob("*.jpg"))

COVER = """<!DOCTYPE html><html><head><meta charset="utf-8"><style>
*{box-sizing:border-box;margin:0}
body{width:1200px;height:630px;overflow:hidden;
  background:radial-gradient(115% 120% at 12% 6%,#152a48 0%,#0b1424 45%,#070b14 100%);
  font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;color:#fff;
  display:grid;grid-template-columns:1fr 430px;gap:0}
.left{padding:64px 10px 64px 68px;display:flex;flex-direction:column;justify-content:center}
h1{font-size:88px;line-height:.98;letter-spacing:-4px;font-weight:750}
h1 span{color:#5b8cf7}
.sub{margin-top:22px;font-size:25px;line-height:1.42;color:#a9bcd9;max-width:560px;font-weight:400}
.chips{display:flex;gap:11px;margin-top:34px;flex-wrap:wrap}
.chip{background:rgba(255,255,255,.07);border:1px solid rgba(255,255,255,.13);border-radius:11px;
  padding:11px 15px}
.chip b{display:block;font-size:22px;font-variant-numeric:tabular-nums;letter-spacing:-.5px}
.chip i{font-style:normal;font-size:11.5px;color:#7f95b8;letter-spacing:.04em;text-transform:uppercase}
.foot{margin-top:40px;font-size:13px;letter-spacing:.13em;text-transform:uppercase;color:#5d7194;
  font-family:ui-monospace,monospace}
.right{background:linear-gradient(180deg,#f7f9fc,#eef2f9);position:relative;overflow:hidden;
  border-left:1px solid rgba(0,0,0,.06)}
.card{position:absolute;left:34px;right:34px;top:78px;background:#fff;border-radius:15px;
  box-shadow:0 18px 44px rgba(12,22,44,.16);padding:17px 18px;color:#12161f}
.card h3{font-size:11px;letter-spacing:.08em;text-transform:uppercase;color:#6b7688;margin-bottom:13px}
.row{display:flex;align-items:center;gap:11px;padding:9px 0;border-top:1px solid #f0f3f8}
.row:first-of-type{border-top:0}
.thumb{width:40px;height:40px;border-radius:7px;background:#dfe6f1;flex:none}
.nm{font-size:12.5px;font-weight:600}
.sc{margin-left:auto;font-size:17px;font-weight:700;font-variant-numeric:tabular-nums}
.b{font-size:10.5px;font-weight:700;padding:3px 8px;border-radius:999px;background:#e3f6ea;color:#0b6b3a}
.b.t{background:#f2f4f8;color:#6b7688}
.pick{margin-top:14px;background:#eef4ff;border:1px solid #cddcfb;border-radius:10px;
  padding:11px 13px;font-size:13px;color:#1d3f7d;line-height:1.45}
</style></head><body>
<div class="left">
  <h1>Fur<span>Good</span></h1>
  <div class="sub">Ranks a shelter's photos of one animal on the visitor's own phone —
    and says honestly how much of the ranking is real.</div>
  <div class="chips">
    <div class="chip"><b>R² 0.084</b><i>measured, on 9,912 photos</i></div>
    <div class="chip"><b>ρ 0.9997</b><i>ranking stability</i></div>
    <div class="chip"><b>$0</b><i>per 1,000 users</i></div>
  </div>
  <div class="foot">PetFinder.my · AI Fur Good · on-device ONNX</div>
</div>
<div class="right"><div class="card">
  <h3>Which one to lead with</h3>
  <div class="row"><div class="thumb" style="background:linear-gradient(135deg,#c9d8f0,#9db6dc)"></div>
    <div><div class="nm">IMG_2216</div><div class="nm" style="color:#8a97ad;font-weight:400;font-size:11px">79th percentile</div></div>
    <div class="sc">49.1</div><div class="b">best</div></div>
  <div class="row"><div class="thumb" style="background:linear-gradient(135deg,#d8d2ea,#b3a9cf)"></div>
    <div><div class="nm">IMG_2214</div><div class="nm" style="color:#8a97ad;font-weight:400;font-size:11px">66th percentile</div></div>
    <div class="sc">40.9</div><div class="b t">−8.2</div></div>
  <div class="row"><div class="thumb" style="background:linear-gradient(135deg,#cfe4d4,#a5c8b0)"></div>
    <div><div class="nm">IMG_2215</div><div class="nm" style="color:#8a97ad;font-weight:400;font-size:11px">50th percentile</div></div>
    <div class="sc">32.9</div><div class="b t">−16.2</div></div>
  <div class="row"><div class="thumb" style="background:linear-gradient(135deg,#e8dccf,#cbb69d)"></div>
    <div><div class="nm">IMG_2218</div><div class="nm" style="color:#8a97ad;font-weight:400;font-size:11px">50th percentile</div></div>
    <div class="sc">32.6</div><div class="b t">−16.5</div></div>
  <div class="pick"><b>Lead with #1.</b> 8.2 points clear of the next photo — outside the
    1.5-point noise band.</div>
</div></div>
</body></html>"""


def main():
    SHOTS.mkdir(parents=True, exist_ok=True)
    (SHOTS / "cover.html").write_text(COVER)
    with sync_playwright() as pw:
        b = pw.chromium.launch(args=["--no-proxy-server", "--proxy-bypass-list=*"])

        # 封面 1200×630 @2x
        c = b.new_page(viewport={"width": 1200, "height": 630}, device_scale_factor=2)
        c.goto("file://" + str(SHOTS / "cover.html"), wait_until="load")
        c.wait_for_timeout(600)
        c.screenshot(path=str(ROOT / "assets" / "cover.png"))
        c.close()

        # 桌面截图
        p = b.new_page(viewport={"width": 1280, "height": 900}, device_scale_factor=2)
        p.goto(SITE, wait_until="domcontentloaded", timeout=30000)
        for _ in range(40):
            if "Add photos" in p.inner_text("#pick"):
                break
            p.wait_for_timeout(500)
        p.set_input_files("#file", [str(f) for f in DEMO])
        for _ in range(60):
            if "Scoring" not in p.inner_text("#pick"):
                break
            p.wait_for_timeout(500)
        p.wait_for_timeout(800)
        p.locator("#rankPanel").screenshot(path=str(SHOTS / "01-ranking.png"))
        p.locator("#evPanel").screenshot(path=str(SHOTS / "02-evidence.png"))
        p.screenshot(path=str(SHOTS / "00-full.png"), full_page=True)
        p.close()

        # 移动端
        m = b.new_page(viewport={"width": 390, "height": 844}, device_scale_factor=2)
        m.goto(SITE, wait_until="domcontentloaded", timeout=30000)
        for _ in range(40):
            if "Add photos" in m.inner_text("#pick"):
                break
            m.wait_for_timeout(500)
        m.set_input_files("#file", [str(f) for f in DEMO[:3]])
        for _ in range(60):
            if "Scoring" not in m.inner_text("#pick"):
                break
            m.wait_for_timeout(500)
        m.wait_for_timeout(600)
        m.screenshot(path=str(SHOTS / "03-mobile.png"), full_page=True)
        m.close()
        b.close()

    for f in sorted(SHOTS.glob("*.png")) + [ROOT / "assets" / "cover.png"]:
        print(f"{f.relative_to(ROOT)}  {f.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
