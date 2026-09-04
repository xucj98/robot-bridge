#!/usr/bin/env python3
"""启动器页面体检 —— 用无头 chromium 真的把页面驱起来点一遍。

页面逻辑（轮询覆盖输入框、失败卡片的原始输出、编排进度）在 pytest 里测不到，
这些又恰恰是最容易出错的地方：**"改完点一下别处，未保存的输入被 1s 轮询覆盖回去"
就是这么漏出去的**，所以这一份留在 scripts/tests/ 里，改完页面跑一次。

依赖一个 chromium（不下载任何东西）：
    RB_CHROME=/path/to/chrome        # 或放着不管，自动找 playwright 缓存里的

用法：
    python scripts/tests/launcher/ui_check.py http://<主臂机IP>:8200/

对运行中的启动器只做**非破坏性**操作：不点一键启动/停止，不保存合法设置
（只试一次非法输入，它必然被拒），跑完设置文件不会有任何变化。
"""

import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

import websockets.sync.client

PORT = 9333


def find_chrome() -> str:
    if os.environ.get("RB_CHROME"):
        return os.environ["RB_CHROME"]
    for pattern in (
        os.path.expanduser("~/.cache/ms-playwright/chromium-*/chrome-linux64/chrome"),
        "/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser",
    ):
        hits = sorted(glob.glob(pattern))
        if hits:
            return hits[-1]
    raise SystemExit("没找到 chromium：装一个，或设 RB_CHROME=<可执行文件>")


class Page:
    """够用就好的 CDP 客户端：起浏览器、导航、在页面里跑 JS。"""

    def __init__(self, url: str):
        self._url = url
        self._profile = tempfile.mkdtemp(prefix="rb-ui-")
        self._proc = subprocess.Popen(
            [find_chrome(), "--headless=new", f"--remote-debugging-port={PORT}",
             "--no-sandbox", "--disable-gpu", "--disable-dev-shm-usage",
             f"--user-data-dir={self._profile}", "about:blank"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self._next_id = 0
        self._ws = None

    def __enter__(self):
        self._wait_devtools()
        self._ws = websockets.sync.client.connect(
            self._target(), max_size=None, open_timeout=15).__enter__()
        self._call("Page.enable")
        self._call("Page.navigate", {"url": self._url})
        for _ in range(60):
            time.sleep(0.5)
            ready = self.eval_js("document.readyState + '|' + location.href") or ""
            if ready.startswith("complete") and self._url.rstrip("/") in ready:
                return self
        raise SystemExit(f"页面加载不出来：{self._url}")

    def __exit__(self, *exc):
        if self._ws is not None:
            self._ws.close()
        self._proc.terminate()
        try:
            self._proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._proc.kill()
        shutil.rmtree(self._profile, ignore_errors=True)

    def eval_js(self, expression: str):
        msg = self._call("Runtime.evaluate",
                         {"expression": expression, "awaitPromise": True,
                          "returnByValue": True, "userGesture": True})
        result = msg.get("result", {})
        if "exceptionDetails" in result:
            raise SystemExit("页面里抛异常：" + json.dumps(
                result["exceptionDetails"], ensure_ascii=False, indent=2))
        return result.get("result", {}).get("value")

    # -- 内部 ----------------------------------------------------------
    def _wait_devtools(self, timeout=20):
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                urllib.request.urlopen(
                    f"http://127.0.0.1:{PORT}/json/version", timeout=1).close()
                return
            except OSError:
                time.sleep(0.3)
        raise SystemExit("chromium 的 devtools 没起来")

    def _target(self, timeout=30):
        deadline = time.time() + timeout
        while time.time() < deadline:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json/list") as f:
                pages = [t for t in json.load(f) if t.get("type") == "page"]
            if pages:
                return pages[0]["webSocketDebuggerUrl"]
            time.sleep(0.3)
        raise SystemExit("没有可用的页面 target")

    def _call(self, method, params=None):
        self._next_id += 1
        id_ = self._next_id
        self._ws.send(json.dumps({"id": id_, "method": method,
                                  "params": params or {}}))
        while True:
            msg = json.loads(self._ws.recv(timeout=180))
            if msg.get("id") == id_:
                return msg


# ----------------------------------------------------------------------
# 检查项（都在页面里跑，返回一行行 "✓/✗ 说明"）
# ----------------------------------------------------------------------
PRELUDE = """
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const out = [];
const ok = (m) => out.push("  ✓ " + m);
const bad = (m) => out.push("  ✗ " + m);
const $ = (id) => document.getElementById(id);
for (let i = 0; i < 40 && !$("in-policy").value; i++) await sleep(250);
"""

CHECKS = {
    "连接与渲染": """
$("conn-dot").classList.contains("on") ? ok("WS 已连接") : bad("WS 没连上");
const cards = document.querySelectorAll("#services .svc");
cards.length === 3 ? ok("三个服务卡片都在") : bad("服务卡片数=" + cards.length);
const labels = [...cards].map((c) => c.querySelector(".svc-name").textContent);
JSON.stringify(labels) === '["主臂","从臂","调度"]'
  ? ok("卡片顺序 主臂/从臂/调度") : bad("卡片顺序异常: " + labels);
$("policy-card").textContent.includes("推理") ? ok("推理行在") : bad("推理行缺失");
document.querySelectorAll(".portal-card").length === 3
  ? ok("控制中心三个入口都在") : bad("控制中心入口不完整");
const ctl = $("link-control").getAttribute("href");
const manager = new URL($("link-manager").getAttribute("href"));
manager.port === "8100" ? ok("模型管理 " + manager.href) : bad("模型管理 href=" + manager.href);
/^http:\\/\\/[\\d.]+:8088\\/$/.test(ctl) ? ok("操作界面 " + ctl) : bad("操作界面 href=" + ctl);
""",

    # 回归：轮询不许覆盖用户没保存的输入（点一下别处就丢是最初的 bug）
    "未保存的输入不能被轮询冲掉": """
const el = $("in-policy");
const original = el.value;
el.value = original.replace(/:\\d+$/, ":9999");
el.dispatchEvent(new Event("input", {bubbles: true}));
el.blur();
await sleep(2500);
el.value.endsWith(":9999") ? ok("点别处 2.5s 后输入还在") : bad("被覆盖回 " + el.value);
el.classList.contains("dirty") ? ok("输入框标黄") : bad("输入框没标记");
$("hint-policy").textContent.includes("未保存") ? ok("旁边提示未保存") : bad("没提示");
$("save-hint").textContent.includes("未保存") ? ok("标题栏提示未保存") : bad("标题栏没提示");
el.value = original;
el.dispatchEvent(new Event("input", {bubbles: true}));
await sleep(1200);
!el.classList.contains("dirty") ? ok("改回原值后标记自动清掉") : bad("标记没清");
""",

    "非法输入": """
const rb = $("in-robot");
const before = rb.value;
rb.value = "这不是地址";
rb.dispatchEvent(new Event("input", {bubbles: true}));
await saveSettings();
await sleep(800);
$("toast").textContent.includes("格式不对") ? ok("当场报错并说明正确写法")
  : bad("没报错: " + $("toast").textContent.slice(0, 40));
rb.value === "这不是地址" ? ok("保存失败保留输入") : bad("输入被冲掉: " + rb.value);
rb.value = before;
rb.dispatchEvent(new Event("input", {bubbles: true}));
""",

    "授权对话框": """
askPassword("robot");
await sleep(300);
$("modal").style.display === "flex" ? ok("弹框打开") : bad("弹框没打开");
$("modal-input").type === "password" ? ok("密码框是 password") : bad("密码框类型不对");
$("modal-body").textContent.includes("不会被保存") ? ok("说明了密码去向") : bad("没说明");
closeModal();
await sleep(200);
$("modal").style.display === "none" && $("modal-input").value === ""
  ? ok("关掉后清空密码") : bad("弹框没关干净");
""",

    # 只有特定状态才出现的渲染：注入一份状态快照直接调 render()
    "失败卡片与编排进度": """
const pane = [];
for (let i = 1; i <= 120; i++) pane.push("日志第 " + i + " 行");
pane.push("OSError: [Errno 98] Address already in use");
pane.push("[process exited — press Enter to close the session]");
state = {
  services: [
    {name:"master",label:"主臂",session:"rb_master",port:9948,location:"local",
     state:"running",since:100,message:"",pane_tail:[]},
    {name:"robot",label:"从臂",session:"rb_robot",port:9946,location:"xr@1.2.3.4",
     state:"error",since:900,message:"进程已退出",pane_tail:pane},
    {name:"scheduler",label:"调度",session:"rb_scheduler",port:8088,location:"local",
     state:"idle",since:null,message:"",pane_tail:[]}],
  policy:{url:"ws://1.2.3.4:8947",reachable:true,model:"/ckpt/39999",metadata:{},message:""},
  settings:{RB_MASTER_SSH:{value:"master-x1pro",editable:true},
            RB_ROBOT_SSH:{value:"jx-x1pro-H1",editable:true},
            RB_SCHEDULER_SSH:{value:"scheduler-host",editable:true},
            RB_POLICY_URL:{value:"ws://1.2.3.4:8947",editable:true},
            readonly:{},path:"/home/xr/.robot_bridge_env.sh"},
  ssh:{robot:{status:"host_key_changed",message:"换过机器"}},
  system:"error",
  flow:{running:false,step:2,failed:true,message:"从臂 没起来（看卡片上的原始输出）",
        steps:["检查设置","检查推理服务","启动主臂与从臂","启动调度","完成"]},
  pending_restart:true, control_port:8088, policy_manager_port:8100,
  scheduler_host:"10.0.0.5", now:0, now_mono:1000,
};
render();
const card = [...document.querySelectorAll("#services .svc")][1];
card.classList.contains("err") ? ok("红卡") : bad("没标红");
const paneEl = card.querySelector(".pane");
if (!paneEl) { bad("原始输出没渲染"); }
else {
  paneEl.textContent.split("\\n").length === 40 ? ok("默认展开 40 行")
    : bad("默认行数=" + paneEl.textContent.split("\\n").length);
  paneEl.textContent.includes("Address already in use") ? ok("能看到真正的报错")
    : bad("看不到报错");
  const more = [...card.querySelectorAll("button")]
    .find((b) => b.textContent.includes("展开全部"));
  more ? ok("有" + more.textContent.trim()) : bad("没有展开全部按钮");
  if (more) {
    more.click(); await sleep(100);
    const n = [...document.querySelectorAll("#services .svc")][1]
      .querySelector(".pane").textContent.split("\\n").length;
    n === pane.length ? ok("展开后是全部 " + n + " 行") : bad("展开后=" + n);
  }
}
const acts = [...card.querySelectorAll("button")].map((b) => b.textContent.trim());
acts.includes("重试") && acts.includes("关闭") ? ok("失败卡片是 [重试][关闭]")
                                              : bad("按钮=" + acts);
$("banner").style.display === "flex" ? ok("待重启横幅显示") : bad("横幅没显示");
$("flow-msg").textContent.includes("从臂") ? ok("显示失败原因") : bad("没显示失败原因");
[...document.querySelectorAll("#flow-steps .step")][2].classList.contains("failed")
  ? ok("失败步骤标红") : bad("失败步骤没标红");
$("ssh-actions-robot").textContent.includes("清除旧记录")
  ? ok("主机密钥变了给出下一步") : bad("没给下一步");
$("portal-control").classList.contains("disabled")
  ? ok("Scheduler 未启动时操作入口置灰") : bad("操作入口没有置灰");
""",
}


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    url = sys.argv[1]

    failures = 0
    with Page(url) as page:
        errors_js = ("window.__errs=[];"
                     "window.addEventListener('error',e=>__errs.push(''+e.message));"
                     "window.addEventListener('unhandledrejection',"
                     "e=>__errs.push(''+e.reason));")
        page.eval_js(errors_js)
        for title, body in CHECKS.items():
            print(f"【{title}】")
            lines = page.eval_js(
                "(async () => {" + PRELUDE + body + "\nreturn out.join('\\n');})()")
            print(lines)
            failures += lines.count("✗")
        js_errors = page.eval_js("JSON.stringify(window.__errs || [])")
        print("【JS 报错】")
        if json.loads(js_errors):
            print("  ✗ " + js_errors)
            failures += 1
        else:
            print("  ✓ 无")

    print()
    print("全部通过" if not failures else f"有 {failures} 项没过")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
