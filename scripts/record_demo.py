#!/usr/bin/env python3
"""录制 3 分钟演示视频：真实 Chromium 跑真实站点，字幕按旁白时长对齐后烧进画面。

旁白由 macOS `say` 生成（assets/vo/*.aiff），每段时长用 ffprobe 读出，
再把每个场景的等待时间设成「旁白时长 + 0.8s」，所以音画天然同步，
不需要后期对轴。录完用 ffmpeg 把旁白拼成一条音轨合流。
"""
import json, subprocess, sys
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
VO = ROOT / "assets" / "vo"
OUTDIR = ROOT / "assets" / "video"
RAW = OUTDIR / "raw"
SITE = "http://127.0.0.1:8099/"
DEMO = sorted(Path("/tmp/demo").glob("*.jpg"))
GAP = 0.8


def dur(p):
    return float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(p)], capture_output=True, text=True).stdout.strip())


SCENES = json.loads((VO / "scenes.json").read_text())

CAPTION_CSS = """
#__cap{position:fixed;left:50%;transform:translateX(-50%);bottom:34px;z-index:99999;
  max-width:1060px;padding:15px 26px;border-radius:14px;background:rgba(10,16,28,.88);
  color:#eef3fb;font:500 20px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
  box-shadow:0 10px 34px rgba(8,14,26,.34);backdrop-filter:blur(9px);
  border:1px solid rgba(255,255,255,.10);opacity:0;transition:opacity .45s ease;text-align:center}
#__cap.on{opacity:1}
#__cap b{color:#8fb4ff}
#__title{position:fixed;inset:0;z-index:99998;display:grid;place-items:center;
  background:radial-gradient(120% 120% at 20% 10%,#12203c 0%,#0a1120 55%,#070c16 100%);
  color:#fff;opacity:1;transition:opacity .8s ease;text-align:center}
#__title.off{opacity:0;pointer-events:none}
#__title .in{max-width:900px;padding:0 40px}
#__title h1{margin:0;font:700 76px/1.05 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
  letter-spacing:-2.5px}
#__title h1 span{color:#5b8cf7}
#__title p{margin:20px 0 0;font:400 22px/1.55 -apple-system,sans-serif;color:#a8bbd8}
#__title .tag{margin-top:30px;font:500 13px/1 ui-monospace,monospace;letter-spacing:.14em;
  color:#5f7398;text-transform:uppercase}
"""


def run():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    for f in RAW.glob("*.webm"):
        f.unlink()

    with sync_playwright() as pw:
        b = pw.chromium.launch(args=["--no-proxy-server", "--proxy-bypass-list=*"])
        ctx = b.new_context(viewport={"width": 1280, "height": 800},
                            record_video_dir=str(RAW),
                            record_video_size={"width": 1280, "height": 800},
                            device_scale_factor=1)
        p = ctx.new_page()
        p.on("pageerror", lambda e: print("PAGEERROR:", e, flush=True))
        p.goto(SITE, wait_until="domcontentloaded", timeout=30000)
        for _ in range(40):
            if "model ready" in p.inner_text("#pick").lower() or \
               "add photos" in p.inner_text("#pick").lower():
                break
            p.wait_for_timeout(500)
        p.add_style_tag(content=CAPTION_CSS)
        p.evaluate("""() => {
            document.documentElement.style.scrollBehavior='smooth';
            const c=document.createElement('div'); c.id='__cap'; document.body.appendChild(c);
            const t=document.createElement('div'); t.id='__title';
            t.innerHTML='<div class="in"><h1>Fur<span>Good</span></h1>'
              +'<p>Pick the cover photo that gets clicked — measured, not guessed.</p>'
              +'<div class="tag">PetFinder.my · AI Fur Good · runs on the phone, costs $0</div></div>';
            document.body.appendChild(t);
        }""")

        def cap(text):
            p.evaluate("""(t)=>{const c=document.getElementById('__cap');
                c.innerHTML=t; c.classList.add('on');}""", text)

        def scroll_to(sel, offset=0):
            p.evaluate("""([s,o])=>{const e=document.querySelector(s);
                const y=e.getBoundingClientRect().top+window.scrollY+o;
                window.scrollTo({top:y,behavior:'smooth'});}""", [sel, offset])

        # ── 场景 1：标题
        p.wait_for_timeout(int(SCENES[0]["dur"] * 1000 * 0.55))
        p.evaluate("document.getElementById('__title').classList.add('off')")
        cap(SCENES[0]["cap"])
        p.wait_for_timeout(int(SCENES[0]["dur"] * 1000 * 0.45) + 800)

        # ── 场景 2：丢 5 张照片 → 打分
        cap(SCENES[1]["cap"])
        p.set_input_files("#file", [str(f) for f in DEMO])
        p.wait_for_timeout(1000)
        p.screenshot(path="/tmp/shot_scoring.png")
        # 等打完分
        for _ in range(40):
            t = p.inner_text("#pick")
            if "Scoring" not in t and "Scoring" not in p.inner_text("#pick"):
                break
            p.wait_for_timeout(500)
        p.wait_for_timeout(int(SCENES[1]["dur"] * 1000) - 7000)

        # ── 场景 3：结论条 + 它测什么
        cap(SCENES[2]["cap"])
        p.wait_for_timeout(1500)
        scroll_to("#claim", -160)
        p.wait_for_timeout(int(SCENES[2]["dur"] * 1000) - 1500 + 800)

        # ── 场景 4：证据表
        cap(SCENES[3]["cap"])
        scroll_to("#evPanel", -30)
        p.wait_for_timeout(int(SCENES[3]["dur"] * 1000) + 800)

        # ── 场景 5：回到排名表
        cap(SCENES[4]["cap"])
        scroll_to("#rankPanel", -90)
        p.wait_for_timeout(int(SCENES[4]["dur"] * 1000) + 800)

        # ── 场景 6：成本
        cap(SCENES[5]["cap"])
        scroll_to("#rankPanel", -90)
        p.evaluate("window.scrollBy({top:520,behavior:'smooth'})")
        p.wait_for_timeout(int(SCENES[5]["dur"] * 1000) + 800)

        # ── 场景 7：收尾
        cap(SCENES[6]["cap"])
        p.evaluate("window.scrollTo({top:0,behavior:'smooth'})")
        p.wait_for_timeout(int(SCENES[6]["dur"] * 1000) + 1200)

        p.screenshot(path="/tmp/shot_final.png")
        video = p.video.path
        ctx.close(); b.close()
        print("video:", video)
        print(json.dumps({"video": video}, ensure_ascii=False))


if __name__ == "__main__":
    run()
