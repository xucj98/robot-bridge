"""Browser-to-Scheduler prompt regression using simulated policy/robot servers.

Optional browser dependencies: pip install playwright && playwright install chromium.
Run with: python -m pytest -q tests/scheduler/test_prompt_ui.py
"""

import json
import threading

import pytest

from robot_bridge.scheduler.control import ControlServer
from tests.scheduler.test_control_server import control_stack  # noqa: F401
from tests.scheduler.test_openpi import FakePhaseBackend, dataset_dir  # noqa: F401
from tests.scheduler.test_openpi_takeover import stack as takeover_stack  # noqa: F401

playwright = pytest.importorskip("playwright.sync_api")


@pytest.fixture(scope="module")
def browser():
    with playwright.sync_playwright() as driver:
        browser = driver.chromium.launch(headless=True)
        yield browser
        browser.close()


@pytest.fixture(params=["openpi", "takeover"])
def ui(request, monkeypatch, browser):
    scheduler = (request.getfixturevalue("control_stack") if request.param == "openpi"
                 else request.getfixturevalue("takeover_stack")[0])
    monkeypatch.setattr(scheduler, "_single_step", True)
    monkeypatch.setattr(scheduler, "_homing_requested", False)
    monkeypatch.setattr(scheduler, "_prompt", scheduler._prompts[0])
    monkeypatch.setattr(scheduler, "_prompts", list(scheduler._prompts))
    server = ControlServer(scheduler, host="127.0.0.1", port=0)
    server.start()
    port = server._server.socket.getsockname()[1]
    page = browser.new_page(viewport={"width": 1000, "height": 1000})
    actions, errors = [], []

    def record(frame):
        message = json.loads(frame)
        if message.get("cmd") == "action":
            actions.append(message)

    page.on("websocket", lambda socket: socket.on("framesent", record))
    page.on("pageerror", lambda error: errors.append(str(error)))
    try:
        page.goto(f"http://127.0.0.1:{port}/")
        playwright.expect(page.locator("#prompt-editor")).to_be_visible()
        yield page, scheduler, actions
        assert errors == []
    finally:
        page.close()
        server.stop()


def apply(page, instruction):
    page.locator("#prompt-apply-btn").click()
    playwright.expect(page.locator("#prompt-current")).to_have_text(instruction, use_inner_text=True)
    playwright.expect(page.locator("#prompt-apply-btn")).to_have_text("已生效")


def test_literal_instruction_reaches_policy_and_presets_still_work(ui, monkeypatch):
    page, scheduler, actions = ui
    field = page.locator("#prompt-instruction")
    literal = '把红杯放到 {box} 旁。🤖\n<img src=x onerror="window.injected=true">'
    field.fill("  " + literal + "  ")
    playwright.expect(page.locator("#prompt-preview")).to_have_text(literal, use_inner_text=True)
    # Polling and blur preserve the draft without silently applying it.
    page.evaluate("refreshStatus()")
    playwright.expect(field).to_have_value("  " + literal + "  ")
    assert actions == []
    # Enter on the submit button must not also invoke the global next-step key.
    page.locator("#prompt-apply-btn").focus()
    page.keyboard.press("Enter")
    playwright.expect(page.locator("#prompt-apply-btn")).to_have_text("已生效")
    assert scheduler._prompt == literal
    assert scheduler._single_step is True
    assert [(a["name"], a["args"]) for a in actions] == [("set_prompt_text", {"prompt": literal})]
    assert page.evaluate("window.injected === undefined")

    received = []
    original_infer = FakePhaseBackend.infer

    def capture(backend, obs):
        received.append(obs["prompt"])
        return original_infer(backend, obs)

    monkeypatch.setattr(FakePhaseBackend, "infer", capture)
    obs = scheduler._robot_client.call(scheduler.build_obs_request())["obs"]
    response = scheduler._policy_client.call({"cmd": "infer", **scheduler.build_policy_obs(obs)})
    assert response["status"] == "ok"
    assert received == [literal]

    field.fill("unfinished draft")
    field.press("Enter")
    field.press_sequentially("rhaps0[]")
    draft = field.input_value()
    assert len(actions) == 1  # typing letters, digits and newline has no side effects
    scheduler._set_prompt_text("external manual_bridge instruction")
    page.evaluate("refreshStatus()")
    playwright.expect(page.locator("#prompt-current")).to_have_text("external manual_bridge instruction")
    playwright.expect(field).to_have_value(draft)
    playwright.expect(page.locator("#prompt-btns .active")).to_have_count(0)
    page.locator("#prompt-btns button").nth(1).click()
    playwright.expect(page.locator("#prompt-current")).to_have_text(scheduler._prompts[1])
    playwright.expect(field).to_have_value(draft)
    assert actions[-1]["name"] == "set_prompt"


def test_templates_validation_and_models_without_presets(ui):
    page, scheduler, actions = ui
    page.locator("#prompt-mode-template").click()
    target = page.locator("#prompt-target")
    target.fill("red cup")
    apply(page, "pick the red cup and put it into the box")
    page.locator("#prompt-template-preset").select_option(label="放到盘子上")
    apply(page, "pick the red cup and put it on the plate")
    template = page.locator("#prompt-template")
    template.fill("Move {target} to {{box}}.\nRelease {target}.")
    target.fill("red {target} $& cup")
    apply(page, "Move red {target} $& cup to {box}.\nRelease red {target} $& cup.")
    for invalid in ("no placeholder", "move {unknown}", "move {target!r}", "move {target} {"):
        template.fill(invalid)
        playwright.expect(page.locator("#prompt-apply-btn")).to_be_disabled()
    template.fill("move {target}")
    target.fill("x" * 201)
    playwright.expect(page.locator("#prompt-validation")).to_have_text("目标物体最多 200 字符")
    playwright.expect(page.locator("#prompt-apply-btn")).to_be_disabled()
    assert len(actions) == 3

    scheduler._prompts = []
    page.evaluate("refreshStatus()")
    playwright.expect(page.locator("#prompt-btns")).to_be_hidden()
    playwright.expect(page.locator("#prompt-editor")).to_be_visible()
    page.locator("#prompt-mode-instruction").click()
    field = page.locator("#prompt-instruction")
    for invalid in (" \n ", "🤖" * 2001):
        field.fill(invalid)
        playwright.expect(page.locator("#prompt-apply-btn")).to_be_disabled()
    literal = "🤖" * 2000
    field.fill(literal)
    playwright.expect(page.locator("#prompt-count")).to_have_text("2000 / 2000")
    apply(page, literal)
    assert scheduler._prompt == literal
    assert actions[-1]["args"]["prompt"] == literal


def test_server_error_disconnect_and_legacy_capability(ui, monkeypatch):
    page, scheduler, actions = ui
    original = scheduler._set_prompt_text
    field = page.locator("#prompt-instruction")
    field.fill("a new task")

    def reject(prompt):
        raise ValueError("test: prompt rejected")

    monkeypatch.setattr(scheduler, "_set_prompt_text", reject)
    page.locator("#prompt-apply-btn").click()
    playwright.expect(page.locator("#prompt-error")).to_have_text("test: prompt rejected")
    playwright.expect(field).to_have_value("a new task")
    playwright.expect(page.locator("#prompt-apply-btn")).to_be_enabled()
    assert scheduler._prompt != "a new task"

    entered, release = threading.Event(), threading.Event()

    def delayed(prompt):
        entered.set()
        assert release.wait(5)
        original(prompt)

    monkeypatch.setattr(scheduler, "_set_prompt_text", delayed)
    try:
        page.locator("#prompt-apply-btn").click()
        assert entered.wait(3)
        playwright.expect(page.locator("#prompt-apply-btn")).to_be_disabled()
        page.evaluate("ws.close()")
        playwright.expect(page.locator("#prompt-error")).to_contain_text("未收到应用结果")
        playwright.expect(field).to_have_value("a new task")
        playwright.expect(page.locator("#prompt-apply-btn")).to_be_disabled()
    finally:
        release.set()
    # Reconnect reads the actual state without replaying the unacknowledged action.
    playwright.expect(page.locator("#conn-dot")).to_have_class("dot on")
    playwright.expect(page.locator("#prompt-current")).to_have_text("a new task")
    assert len(actions) == 2

    original_actions = scheduler.control_actions

    def legacy_actions():
        return {name: callback for name, callback in original_actions().items() if name != "set_prompt_text"}

    monkeypatch.setattr(scheduler, "control_actions", legacy_actions)
    page.evaluate("refreshStatus()")
    playwright.expect(page.locator("#prompt-editor")).to_be_hidden()
    playwright.expect(page.locator("#prompt-btns")).to_be_visible()
    page.locator("#prompt-btns button").first.click()
    playwright.expect(page.locator("#prompt-current")).to_have_text(scheduler._prompts[0])
