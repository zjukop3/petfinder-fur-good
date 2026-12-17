#!/usr/bin/env python3
"""把 FurGood 提交到 Kaggle「PetFinder.my - AI Fur Good」的 Writeup 表单。

Kaggle 的 hackathon 提交没有公开 API（competitions 服务里只有榜单型的
create_submission / create_code_submission / create_competition_solution），提交物
本身就是一篇 Writeup（7 项 checklist：Basic Details / Card & Thumbnail / Track /
Media Gallery / Video / Description / Project Links）。所以用 Playwright + 从 Chrome
解出的登录 cookie 走真实 UI。

    /tmp/pwv/bin/python scripts/kaggle_submit.py --dry-run   # 填到 7/7 后停下
    /tmp/pwv/bin/python scripts/kaggle_submit.py             # 填 + 点 Submit
    /tmp/pwv/bin/python scripts/kaggle_submit.py --fresh     # 不用草稿，从 New Writeup 开始
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, "/tmp")
from kg_open import cookies_for                      # noqa: E402
from playwright.sync_api import sync_playwright      # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
COMP = "https://www.kaggle.com/competitions/petfinder-ai-fur-good/writeups"
TITLE = "FurGood: pick the cover photo that gets clicked"
SUBTITLE = ("An on-device photo ranker for shelters, shipped with the measurements "
            "that killed half of its features.")
DESC = (ROOT / "docs" / "kaggle_writeup.txt").read_text()
COVER = ROOT / "assets" / "cover-560.png"
SHOTS = [ROOT / "assets" / "screens" / f for f in
         ("01-ranking.png", "02-evidence.png", "03-mobile.png")]
VIDEO = "https://zjukop3.github.io/petfinder-ai-fur-good/video/furgood-demo.mp4"
LINKS = [
    ("FurGood - live system (static, free, runs on the visitor's CPU)",
     "https://zjukop3.github.io/petfinder-ai-fur-good/",
     "Drop several photos of one animal, get them ranked, and see what 9,912 shelter photos say about photo advice."),
    ("Source repository",
     "https://github.com/zjukop3/petfinder-fur-good",
     "Notebook, training and evaluation scripts, the static site, and the measurement pipeline behind every number."),
    ("Public Kaggle Notebook - reproduces every number",
     "https://www.kaggle.com/code/zjukop1/furgood-measure-first-then-build-what-survives",
     "Baseline, ridge, metadata ablation, flag-effect table, re-shoot experiment, ONNX export, stability study."),
]
DRY = "--dry-run" in sys.argv
FRESH = "--fresh" in sys.argv


def log(*a):
    print(*a, flush=True)


def body(p):
    return p.inner_text("body")


def checklist(p):
    m = re.search(r"(\d) of (\d) complete", body(p))
    return m.group(0) if m else "?"


def wait_body(p, minimum=800, tries=25):
    for _ in range(tries):
        p.wait_for_timeout(1200)
        if len(body(p)) >= minimum:
            return


def dismiss_tos(p):
    for label in ("OK, Got it.", "Got it"):
        try:
            el = p.get_by_role("button", name=label, exact=True)
            if el.count():
                el.first.click(timeout=3000)
                p.wait_for_timeout(1500)
                return
        except Exception:
            pass


def buttons(p, limit=40):
    return [x for x in p.eval_on_selector_all(
        "button,[role=button]",
        "els=>els.map(e=>(e.innerText||'').replace(/\\s+/g,' ').trim())") if x and len(x) < limit]


def click(p, name, timeout=8000, last=False):
    for loc in (p.get_by_role("button", name=name, exact=True),
                p.locator(f"button:has-text('{name}')")):
        try:
            n = loc.count()
            if n:
                (loc.last if last else loc.first).click(timeout=timeout)
                return True
        except Exception:
            continue
    return False


def open_editor(p):
    p.goto(COMP, wait_until="domcontentloaded", timeout=60000)
    wait_body(p)
    dismiss_tos(p)
    wait_body(p)
    if not FRESH:
        try:
            card = p.locator("text=Draft (In Progress)").first
            if card.count():
                card.click(timeout=6000)
                p.wait_for_timeout(6000)
                if p.locator('textarea[aria-label="Project Description"]').count():
                    log("· 打开了已有草稿")
                    return True
        except Exception as e:
            log("  草稿打开失败，改新建:", str(e)[:60])
    if not click(p, "New Writeup", timeout=12000):
        return False
    p.wait_for_selector('textarea[aria-label="Project Description"]', timeout=30000)
    p.wait_for_timeout(2000)
    log("· 新建 writeup")
    return True


def fill_fields(p):
    p.fill('input[name="title"]', TITLE)
    p.fill('input[name="subtitle"]', SUBTITLE)
    cur = p.eval_on_selector('textarea[aria-label="Project Description"]', "e=>e.value")
    if len(cur) < len(DESC) - 50:          # 草稿里没有就整体填
        p.fill('textarea[aria-label="Project Description"]', DESC)
        log("· 描述已写入")
    else:
        log("· 描述已存在，跳过")
    p.wait_for_timeout(2000)
    w = re.findall(r"(\d[\d,]*)\s*Words", body(p))
    log("· 词数:", w[:1] or "?", "| checklist:", checklist(p))


def set_cover(p):
    if not click(p, "Edit image"):
        log("!! 没有 Edit image")
        return
    p.wait_for_timeout(2500)
    p.locator("input[type=file][accept*='.png']").first.set_input_files(str(COVER))
    p.wait_for_timeout(3500)
    log("· 封面 Save:", click(p, "Save"))
    p.wait_for_timeout(3000)


def upload_one_image(p, shot):
    """Add Image → Upload Image → Browse Files → 选文件 → 裁剪视图 Save。"""
    if not click(p, "Add Image", last=True):
        return False
    p.wait_for_timeout(2000)
    if not click(p, "Upload Image", last=True):
        return False
    p.wait_for_timeout(2500)
    try:
        with p.expect_file_chooser(timeout=12000) as fc:
            if not click(p, "Browse Files", last=True):
                raise RuntimeError("no Browse Files")
        fc.value.set_files(str(shot))
    except Exception as e:
        log("   !! 选文件失败:", shot.name, str(e)[:80])
        return False
    p.wait_for_timeout(6000)
    # 上传后会进裁剪视图（"Select Preview Crop"），必须 Save 才回到画廊
    for _ in range(3):
        if "Select Preview Crop" in body(p):
            click(p, "Save")
            p.wait_for_timeout(5000)
        else:
            break
    log("   · 已上传:", shot.name)
    return True


def add_media(p):
    if not click(p, "Add videos or photos"):
        log("!! 打不开媒体框")
        return
    p.wait_for_timeout(3000)
    for shot in SHOTS:
        upload_one_image(p, shot)

    # 视频：输入框 placeholder 是 "Paste a YouTube URL"
    try:
        if click(p, "Add Video", last=True):
            p.wait_for_timeout(2500)
            box = p.locator("input[placeholder*='YouTube']").last
            if box.count():
                box.fill(VIDEO)
                p.wait_for_timeout(800)
                p.keyboard.press("Enter")
                p.wait_for_timeout(5000)
                err = [l for l in body(p).splitlines()
                       if any(k in l.lower() for k in ("youtube", "invalid", "must"))]
                log("   · 视频链接已填:", VIDEO, "| 提示:", err[:2])
            else:
                log("   !! 没有 YouTube 输入框")
        else:
            log("   !! 没有 Add Video")
    except Exception as e:
        log("   !! 视频失败:", str(e)[:100])

    p.screenshot(path="/tmp/kg_media2.png", full_page=True)
    log("· 媒体框 Save:", click(p, "Save"))
    p.wait_for_timeout(8000)


def close_dialogs(p):
    for _ in range(3):
        if "Insert Resource" in body(p) or "Add Photos or Videos" in body(p):
            p.keyboard.press("Escape")
            p.wait_for_timeout(1200)
        else:
            break


def add_links(p):
    """Add a link → Insert Resource（External Links）→ URL/Title/Description → Insert。"""
    ok = 0
    for title, url, desc in LINKS:
        close_dialogs(p)
        opened = False
        for attempt in range(3):
            # 第一条叫 "Add a link"，之后变成 "Add another link"
            for label in ("Add a link", "Add another link"):
                if click(p, label, timeout=6000):
                    opened = True
                    break
            if opened:
                break
            p.wait_for_timeout(2000)
        if not opened:
            log("!! 打不开 Insert Resource:", url)
            continue
        p.wait_for_timeout(2500)
        try:
            p.locator("input[name='url']").last.fill(url)
            p.locator("input[name='title']").last.fill(title)
            d = p.locator("input[name='description'], textarea[name='description']")
            if d.count():
                d.last.fill(desc)
            p.wait_for_timeout(700)
            if click(p, "Insert", timeout=6000):
                p.wait_for_timeout(3500)
                ok += 1
                log("· 链接已加:", url)
            else:
                log("!! Insert 未出现:", url)
        except Exception as e:
            log("!! 链接失败:", url, str(e)[:90])
            p.keyboard.press("Escape")
            p.wait_for_timeout(1500)
    close_dialogs(p)
    return ok


def main():
    log("dry-run:", DRY, "| fresh:", FRESH)
    with sync_playwright() as pw:
        b = pw.chromium.launch(args=["--no-proxy-server", "--proxy-bypass-list=*"])
        ctx = b.new_context(viewport={"width": 1500, "height": 1100})
        n = 0
        for c in cookies_for("kaggle.com"):
            try:
                ctx.add_cookies([c]); n += 1
            except Exception:
                pass
        log(f"· cookie {n} 条")
        p = ctx.new_page()
        if not open_editor(p):
            log("!! 打不开编辑器")
            b.close(); return 1

        fill_fields(p)
        set_cover(p)
        add_media(p)
        add_links(p)
        p.wait_for_timeout(2000)
        log("· 存草稿:", click(p, "Save Draft"), "| checklist:", checklist(p))
        p.wait_for_timeout(8000)
        log("· 存后 checklist:", checklist(p))
        p.screenshot(path="/tmp/kg_form_final.png", full_page=True)
        t = body(p)
        log("· 仍缺:", [x for x in ("Basic Details", "Card and Thumbnail Image", "Media Gallery",
                                  "Video", "Project Links") if x in t][:6])

        sub = p.get_by_role("button", name="Submit", exact=True)
        enabled = bool(sub.count()) and sub.first.is_enabled()
        log("· Submit 可用:", enabled)
        if DRY or not enabled:
            ctx.storage_state(path="/tmp/kg_state.json")
            b.close(); return 0
        sub.first.click(timeout=8000)
        p.wait_for_timeout(10000)
        log("· 已点 Submit · URL:", p.url)
        p.screenshot(path="/tmp/kg_submitted.png", full_page=True)
        log(body(p)[-1000:])
        b.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
