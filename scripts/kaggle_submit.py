#!/usr/bin/env python3
"""把 FurGood 提交到 Kaggle「PetFinder.my - AI Fur Good」的 Writeup 表单。

Kaggle 的 hackathon 提交没有公开 API（competitions 服务里只有 create_submission /
create_code_submission / create_competition_solution，都是榜单型的），提交物就是一篇
Writeup。所以这里用 Playwright + 从 Chrome 解出的登录 cookie 走真实 UI：

  Writeups 页 → New Writeup → 填 Title / Subtitle / Description
  → 传 560×280 封面 → 往媒体库塞截图 → Create

    /tmp/pwv/bin/python scripts/kaggle_submit.py            # 真提交
    /tmp/pwv/bin/python scripts/kaggle_submit.py --dry-run  # 只填不点 Create
"""
import json
import sys
import time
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
DRY = "--dry-run" in sys.argv


def log(*a):
    print(*a, flush=True)


def wait_body(p, minimum=800, tries=25):
    for _ in range(tries):
        p.wait_for_timeout(1200)
        if len(p.inner_text("body")) >= minimum:
            return True
    return False


def dismiss_tos(p):
    for label in ("OK, Got it.", "Got it"):
        try:
            el = p.get_by_role("button", name=label, exact=True)
            if el.count():
                el.first.click(timeout=3000)
                p.wait_for_timeout(1500)
                log("· ToS 已关闭")
                return
        except Exception:
            pass


def open_editor(p):
    p.goto(COMP, wait_until="domcontentloaded", timeout=60000)
    wait_body(p)
    dismiss_tos(p)
    wait_body(p)
    p.get_by_role("button", name="New Writeup", exact=True).first.click(timeout=10000)
    p.wait_for_selector('textarea[aria-label="Project Description"]', timeout=30000)
    p.wait_for_timeout(2500)
    log("· 编辑器已打开")


def counters(p):
    """读三个计数器：Title x/80、Subtitle x/140、Description x Words。"""
    txt = p.inner_text("body")
    out = {}
    lines = [l.strip() for l in txt.splitlines() if l.strip()]
    for i, l in enumerate(lines):
        if l == "Words" and i:
            try:
                out["words"] = int(lines[i - 1])
            except ValueError:
                pass
        if "/" in l and l.replace(" ", "").split("/")[0].isdigit():
            a, b = l.split("/")[0].strip(), l.split("/")[1].strip()
            if b.startswith("80"):
                out["title"] = (int(a), int(b))
            elif b.startswith("140"):
                out["subtitle"] = (int(a), int(b))
    return out


def main():
    log("dry-run:", DRY)
    with sync_playwright() as pw:
        b = pw.chromium.launch(args=["--no-proxy-server", "--proxy-bypass-list=*"])
        ctx = b.new_context(viewport={"width": 1500, "height": 1100})
        n = 0
        for c in cookies_for("kaggle.com"):
            try:
                ctx.add_cookies([c])
                n += 1
            except Exception:
                pass
        log(f"· 注入 cookie {n} 条")
        p = ctx.new_page()
        open_editor(p)

        # ── 基本字段
        p.fill('input[name="title"]', TITLE)
        p.fill('input[name="subtitle"]', SUBTITLE)
        p.fill('textarea[aria-label="Project Description"]', DESC)
        p.wait_for_timeout(2500)
        c = counters(p)
        log("· 计数器:", c)
        slug = p.eval_on_selector_all("input,textarea", "e=>e.length")
        log("· 字段数:", slug)
        body = p.inner_text("body")
        if "LIVE SYSTEM" not in body:
            log("!! 描述正文没有出现在 DOM 里")
        if c.get("words", 0) > 1500:
            log(f"!! 词数 {c['words']} 超过 1500，停止")
            b.close()
            return 1

        # ── 封面
        try:
            with p.expect_file_chooser(timeout=15000) as fc:
                p.get_by_role("button", name="Edit image").first.click(timeout=8000)
            fc.value.set_files(str(COVER))
            p.wait_for_timeout(4000)
            log("· 封面已选:", COVER.name)
            for name in ("Save", "Done", "Apply", "Crop", "Upload"):
                try:
                    btn = p.get_by_role("button", name=name, exact=True)
                    if btn.count() and btn.first.is_visible():
                        btn.first.click(timeout=3000)
                        p.wait_for_timeout(2500)
                        log("· 封面对话框点击:", name)
                        break
                except Exception:
                    pass
        except Exception as e:
            log("!! 封面上传失败:", str(e)[:160])

        # ── 媒体库（截图）
        try:
            with p.expect_file_chooser(timeout=15000) as fc:
                p.get_by_role("button", name="Add videos or photos").first.click(timeout=8000)
            fc.value.set_files([str(s) for s in SHOTS])
            p.wait_for_timeout(9000)
            log("· 已选截图", len(SHOTS), "张")
            for name in ("Done", "Save", "Add"):
                try:
                    btn = p.get_by_role("button", name=name, exact=True)
                    if btn.count() and btn.first.is_visible():
                        btn.first.click(timeout=3000)
                        p.wait_for_timeout(2500)
                        log("· 媒体对话框点击:", name)
                        break
                except Exception:
                    pass
        except Exception as e:
            log("!! 截图上传失败:", str(e)[:160])

        p.screenshot(path="/tmp/kg_form_filled.png", full_page=True)
        if DRY:
            log("· dry-run：不点 Create")
            ctx.storage_state(path="/tmp/kg_state.json")
            b.close()
            return 0

        # ── Create
        try:
            p.get_by_role("button", name="Create", exact=True).first.click(timeout=10000)
            p.wait_for_timeout(9000)
            log("· 已点击 Create")
        except Exception as e:
            log("!! Create 点击失败:", str(e)[:200])
            b.close()
            return 1

        p.screenshot(path="/tmp/kg_after_create.png", full_page=True)
        log("URL:", p.url)
        tail = p.inner_text("body")
        for kw in ("submitted", "Submitted", "error", "Error", "required", "publish",
                   "Publish", "visibility", "Writeup"):
            if kw in tail:
                log(f"· 页面含 {kw!r}")
        log("---- 页面文本（后 900 字）----")
        log(tail[-900:])
        ctx.storage_state(path="/tmp/kg_state.json")
        b.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
