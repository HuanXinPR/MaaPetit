"""Unit tests for deterministic camera sub-stepping and opt-in MCP game bridge."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
# 保持 `agent/` 优先于 `ai/`，避免 `ai/diagnostics.py` 遮蔽 `agent/diagnostics.py`。
for _p in (str(ROOT / "ai"), str(ROOT), str(ROOT / "agent")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestDeterministicCameraSteps(unittest.TestCase):
    def test_plan_camera_steps_exact_sum_and_small_passthrough(self):
        from navigation.controller import plan_camera_steps

        self.assertEqual(plan_camera_steps(0, 0), [])
        self.assertEqual(plan_camera_steps(24, -12), [(24, -12)])
        self.assertEqual(plan_camera_steps(-48, 48), [(-48, 48)])

        for dx, dy in ((210, 0), (-359, 75), (1000, -299), (49, -1), (-123, -245)):
            steps = plan_camera_steps(dx, dy)
            self.assertGreaterEqual(len(steps), 2)
            self.assertLessEqual(len(steps), 10)
            self.assertEqual(sum(s[0] for s in steps), dx, (dx, dy, steps))
            self.assertEqual(sum(s[1] for s in steps), dy, (dx, dy, steps))
            # 确定性验证：重复调用输出完全一致（无随机抖动）。
            self.assertEqual(steps, plan_camera_steps(dx, dy))

    def test_relative_camera_splits_large_turn_and_stops_on_focus_loss(self):
        from navigation import controller as ctrl_mod

        sent: list[tuple[int, int]] = []

        class _FakeJob:
            def __init__(self, ok=True):
                self.succeeded = ok

            def wait(self):
                return self

        class _FakeController:
            def post_relative_move(self, dx, dy):
                sent.append((dx, dy))
                return _FakeJob(True)

        class _FakeAdapter:
            def __init__(self, *a, **k):
                self.calls = 0

            def check(self):
                pass

            def foreground(self):
                self.calls += 1
                return True

        with (
            mock.patch.object(ctrl_mod, "ForegroundInput", _FakeAdapter),
            mock.patch.object(ctrl_mod.wall_time, "sleep"),
            mock.patch("task_control.active_session", return_value=None),
        ):
            ok = ctrl_mod.relative_camera(_FakeController(), 200, -40)
        self.assertTrue(ok)
        self.assertEqual(len(sent), 5)
        self.assertEqual(sum(x for x, _ in sent), 200)
        self.assertEqual(sum(y for _, y in sent), -40)

        sent.clear()

        class _DropFocusAdapter(_FakeAdapter):
            def foreground(self):
                self.calls += 1
                return self.calls <= 2

        with (
            mock.patch.object(ctrl_mod, "ForegroundInput", _DropFocusAdapter),
            mock.patch.object(ctrl_mod.wall_time, "sleep"),
            mock.patch("task_control.active_session", return_value=None),
        ):
            ok2 = ctrl_mod.relative_camera(_FakeController(), 240, 0)
        self.assertFalse(ok2)
        self.assertEqual(len(sent), 2)


class TestMcpGameBridge(unittest.TestCase):
    def setUp(self):
        self.mcp = _load_module("maapetit_mcp_test", ROOT / "ai" / "mcp_server.py")
        self.gb = _load_module("game_bridge", ROOT / "ai" / "game_bridge.py")

    def test_default_mode_hides_game_control_tools(self):
        self.mcp.ALLOW_WRITE = False
        self.mcp.ALLOW_GAME_CONTROL = False
        names = {t["name"] for t in self.mcp.handle({"method": "tools/list"})["tools"]}
        self.assertIn("list_tasks", names)
        self.assertNotIn("capture_game_screen", names)
        self.assertNotIn("move_camera", names)
        res = self.mcp.handle({"method": "tools/call", "params": {"name": "move_camera", "arguments": {"dx": 10, "dy": 0}}})
        self.assertTrue(res["isError"])

    def test_opt_in_flag_exposes_all_seven_game_tools(self):
        self.mcp.ALLOW_WRITE = False
        self.mcp.ALLOW_GAME_CONTROL = True
        names = {t["name"] for t in self.mcp.handle({"method": "tools/list"})["tools"]}
        expected = {
            "find_game_window", "capture_game_screen", "inspect_water_vision",
            "move_camera", "game_key_action", "game_click", "run_task_entry",
        }
        self.assertTrue(expected.issubset(names))
        init = self.mcp.handle({"method": "initialize"})
        self.assertIn("--allow-game-control", init["instructions"])

    def test_validate_key_action_allowlist_and_bounds(self):
        key, vk, hold = self.gb.validate_key_action("w", 0.5)
        self.assertEqual((key, vk, hold), ("W", ord("W"), 0.5))
        with self.assertRaises(self.gb.BridgeError):
            self.gb.validate_key_action("WIN", 0.1)
        with self.assertRaises(self.gb.BridgeError):
            self.gb.validate_key_action("ALT+F4", 0.1)
        with self.assertRaises(self.gb.BridgeError):
            self.gb.validate_key_action("W", 5.0)
        with self.assertRaises(self.gb.BridgeError):
            self.gb.validate_key_action("W", True)

    def test_resolve_safe_image_path_blocks_traversal(self):
        with self.assertRaises(self.gb.BridgeError):
            self.gb._resolve_safe_image_path(ROOT, r"C:\Windows\win.ini")
        with self.assertRaises(self.gb.BridgeError):
            self.gb._resolve_safe_image_path(ROOT, "..\\outside.png")

    def test_mask_uid_in_frame_masks_bottom_right_only(self):
        try:
            import numpy as np
        except ModuleNotFoundError:
            self.skipTest("numpy not installed")
        img = np.full((720, 1280, 3), 240, dtype=np.uint8)
        masked = self.gb.mask_uid_in_frame(img)
        # 右下角 UID 区域被涂暗，左下角与左上角不受影响。
        self.assertTrue((masked[700:720, 1140:1280] == 24).all())
        self.assertTrue((masked[700:720, 0:200] == 240).all())
        self.assertTrue((masked[0:50, 0:200] == 240).all())
        # 不修改原数组。
        self.assertTrue((img[700, 1200] == 240).all())

    def test_capture_tuple_result_emits_image_block(self):
        self.mcp.ALLOW_GAME_CONTROL = True
        fake_pair = ({"path": "debug/mcp_captures/x.png", "uid_masked": True}, {"type": "image", "data": "AA==", "mimeType": "image/jpeg"})
        with mock.patch.object(self.mcp, "tool_capture_game_screen", return_value=fake_pair):
            orig = self.mcp.GAME_CONTROL_TOOLS["capture_game_screen"]
            self.mcp.GAME_CONTROL_TOOLS["capture_game_screen"] = (lambda a: fake_pair, orig[1], orig[2], orig[3])
            try:
                out = self.mcp.handle({"method": "tools/call", "params": {"name": "capture_game_screen", "arguments": {"return_image": True}}})
            finally:
                self.mcp.GAME_CONTROL_TOOLS["capture_game_screen"] = orig
        self.assertFalse(out["isError"])
        self.assertEqual(len(out["content"]), 2)
        self.assertEqual(out["content"][1]["type"], "image")
        self.assertTrue(json.loads(out["content"][0]["text"])["uid_masked"])

    def test_default_readonly_mode_hides_all_write_and_game_tools(self):
        self.mcp.ALLOW_WRITE = False
        self.mcp.ALLOW_GAME_CONTROL = False
        names = {t["name"] for t in self.mcp.handle({"method": "tools/list"})["tools"]}
        self.assertEqual(len(names), 10)
        self.assertTrue(names.isdisjoint(self.mcp.WRITE_TOOLS.keys()))
        self.assertTrue(names.isdisjoint(self.mcp.GAME_CONTROL_TOOLS.keys()))
        for blocked in ("remove_task", "set_page_loop", "apply_task_config_batch", "restore_config_backup",
                        "manage_session_overrides", "reload_runtime", "start_task", "restart_task", "ocr_game_region"):
            res = self.mcp.handle({"method": "tools/call", "params": {"name": blocked, "arguments": {}}})
            self.assertTrue(res["isError"], blocked)

        self.mcp.ALLOW_WRITE = True
        self.mcp.ALLOW_GAME_CONTROL = True
        all_names = {t["name"] for t in self.mcp.handle({"method": "tools/list"})["tools"]}
        self.assertEqual(len(all_names), 36)
        self.assertIn("set_page_loop", all_names)
        self.assertIn("restart_task", all_names)


class TestTaskRunnerAndOverrides(unittest.TestCase):
    def setUp(self):
        self.gb = _load_module("game_bridge", ROOT / "ai" / "game_bridge.py")
        self.diag = _load_module("ai.diagnostics", ROOT / "ai" / "diagnostics.py")
        _load_module("override_builder", ROOT / "ai" / "override_builder.py")
        self.tr = _load_module("task_runner", ROOT / "ai" / "task_runner.py")
        self.iface = {
            "version": "0.1.7",
            "global_options": ["GameKey_Skip"],
            "tasks": [
                {"name": "demo_task", "entry": "MaaPetit_Demo", "group": ["daily"],
                 "option": ["Opt_Select", "Opt_Switch", "Opt_Check", "Opt_Input"],
                 "pipeline_override": {"MaaPetit_Demo": {"custom_action_param": {"base": 1, "rounds": 1}}}},
                {"name": "second_task", "entry": "MaaPetit_Second", "group": ["daily"], "option": []},
                {"name": "secret_dev", "entry": "MaaPetit_Dev", "developer_only": True, "group": ["daily"]},
                {"name": "hidden_group_task", "entry": "MaaPetit_Hidden", "group": ["developer"]},
                {"name": "inspect_daily_ui", "entry": "MaaPetit_InspectUI", "group": ["developer"]},
            ],
            "options": {
                "GameKey_Skip": {"type": "select", "cases": [
                    {"name": "space", "pipeline_override": {"MaaPetit_Key_Skip": {"custom_action_param": {"key": "Space"}}}},
                ]},
                "Opt_Select": {"type": "select", "cases": [
                    {"name": "fast", "option": ["Opt_Nested"],
                     "pipeline_override": {"MaaPetit_Demo": {"custom_action_param": {"mode": "fast", "rounds": 3}}}},
                ]},
                "Opt_Nested": {"type": "switch", "cases": [
                    {"name": "Yes", "pipeline_override": {"MaaPetit_Demo": {"custom_action_param": {"nested": True}}}},
                ]},
                "Opt_Switch": {"type": "switch", "cases": [
                    {"name": "Yes", "pipeline_override": {"MaaPetit_Demo": {"custom_action_param": {"auto_eat": True}}}},
                    {"name": "No", "pipeline_override": {"MaaPetit_Demo": {"custom_action_param": {"auto_eat": False}}}},
                ]},
                "Opt_Check": {"type": "checkbox", "cases": [
                    {"name": "a", "pipeline_override": {"MaaPetit_Demo": {"custom_action_param": {"mods": {"a": True}}}}},
                    {"name": "b", "pipeline_override": {"MaaPetit_Demo": {"custom_action_param": {"mods": {"b": True}}}}},
                ]},
                "Opt_Input": {"type": "input",
                              "inputs": [{"name": "target", "default": "默认"},
                                         {"name": "limit", "default": "10", "pipeline_type": "int"}],
                              "pipeline_override": {"MaaPetit_Demo": {"custom_action_param": {
                                  "target": "{target}", "tag": "hi-{target}", "limit": "{limit}"}}}},
            },
        }
        self.cfg = {
            "globalOptionValues": {"GameKey_Skip": {"type": "select", "caseName": "space"}},
            "instances": [{"id": "p1", "name": "默认页", "tasks": [{
                "taskName": "demo_task", "enabled": True,
                "optionValues": {
                    "Opt_Select": {"type": "select", "caseName": "fast"},
                    "Opt_Nested": {"type": "switch", "value": True},
                    "Opt_Switch": {"type": "switch", "value": False},
                    "Opt_Check": {"type": "checkbox", "caseNames": ["a", "b"]},
                    "Opt_Input": {"type": "input", "values": {"target": "萨飞里", "limit": "42"}},
                },
            }]}],
        }

    def test_resolve_allowed_task_filters_dev_and_allows_inspect(self):
        self.assertEqual(self.tr.resolve_allowed_task(self.iface, "demo_task")["entry"], "MaaPetit_Demo")
        self.assertEqual(self.tr.resolve_allowed_task(self.iface, "inspect_daily_ui")["entry"], "MaaPetit_InspectUI")
        for bad in ("secret_dev", "hidden_group_task", "unknown_task", ""):
            with self.assertRaises(self.gb.BridgeError):
                self.tr.resolve_allowed_task(self.iface, bad)

    def test_build_task_pipeline_override_types_and_precedence(self):
        ov = self.tr.build_task_pipeline_override(
            self.iface, self.cfg, "demo_task",
            session_overrides={
                "demo_task": {"custom_action_param": {"rounds": 7, "from_sess": True}},
                "ExtraNode": {"timeout": 1234},
            },
            param_override={"rounds": 99, "explicit": "yes"},
        )
        self.assertEqual(ov["MaaPetit_Key_Skip"]["custom_action_param"]["key"], "Space")
        self.assertEqual(ov["ExtraNode"]["timeout"], 1234)
        cap = ov["MaaPetit_Demo"]["custom_action_param"]
        self.assertEqual(cap["base"], 1)
        self.assertEqual(cap["mode"], "fast")
        self.assertTrue(cap["nested"])
        self.assertFalse(cap["auto_eat"])
        self.assertEqual(cap["mods"], {"a": True, "b": True})
        self.assertEqual(cap["target"], "萨飞里")
        self.assertEqual(cap["tag"], "hi-萨飞里")
        self.assertEqual(cap["limit"], 42)
        self.assertTrue(cap["from_sess"])
        self.assertEqual(cap["rounds"], 99)
        self.assertEqual(cap["explicit"], "yes")

        # 回归：单趟 {field} 替换不二次展开，且同名子节点不阻断 task_name -> entry 映射。
        import copy
        iface2 = copy.deepcopy(self.iface)
        iface2["tasks"][0]["pipeline_override"]["demo_task"] = {"noop": True}
        iface2["options"]["Opt_Input"]["pipeline_override"]["MaaPetit_Demo"]["custom_action_param"]["combo"] = "{target}:{limit}"
        cfg2 = copy.deepcopy(self.cfg)
        cfg2["instances"][0]["tasks"][0]["optionValues"]["Opt_Input"]["values"] = {"target": "{limit}", "limit": "42"}
        ov2 = self.tr.build_task_pipeline_override(
            iface2, cfg2, "demo_task",
            session_overrides={"demo_task": {"custom_action_param": {"mapped": True}}},
        )
        self.assertEqual(ov2["MaaPetit_Demo"]["custom_action_param"]["combo"], "{limit}:42")
        self.assertTrue(ov2["MaaPetit_Demo"]["custom_action_param"]["mapped"])

    def test_async_runner_start_status_stop_queue_and_reload(self):
        import tempfile, threading, time, types

        runner = self.tr.ManagedTaskRunner()
        idle_stop = runner.stop_task()
        self.assertFalse(idle_stop["stopped"])
        self.assertEqual(idle_stop["state"], "idle")

        # 内存热覆盖 CRUD + 上限校验
        runner.manage_session_overrides("set", target="demo_task", override={"timeout": 500})
        self.assertEqual(runner.get_session_overrides()["count"], 1)
        runner.manage_session_overrides("delete", target="demo_task")
        self.assertEqual(runner.get_session_overrides()["count"], 0)
        for i in range(self.tr.MAX_SESSION_OVERRIDES):
            runner.manage_session_overrides("set", target=f"N{i}", override={"x": i})
        with self.assertRaises(self.gb.BridgeError):
            runner.manage_session_overrides("set", target="OVER", override={})
        runner.manage_session_overrides("clear")

        class _WaitJob:
            def __init__(self, release_ev: threading.Event, ok=True):
                self._ev = release_ev
                self.succeeded = ok
            @property
            def done(self):
                return self._ev.is_set()
            def wait(self):
                return self

        class _FakeHandler:
            def __init__(self, settled=True):
                self.callback_finished = threading.Event()
                if settled:
                    self.callback_finished.set()

        started_ev = threading.Event()
        release_ev = threading.Event()

        class _FakeTasker:
            def __init__(self, outcomes=None, block=False):
                self.outcomes = list(outcomes or [True])
                self.block = block
                self.stopped_called = False
                self.calls = []
            def post_task(self, entry, ov):
                self.calls.append((entry, ov))
                if self.block:
                    started_ev.set()
                    return _WaitJob(release_ev, True)
                ok = self.outcomes.pop(0) if self.outcomes else True
                ev = threading.Event()
                ev.set()
                return _WaitJob(ev, ok)
            def post_stop(self):
                self.stopped_called = True
                release_ev.set()
                ev = threading.Event()
                ev.set()
                return _WaitJob(ev, True)

        connect_ok = lambda r: (object(), {"hwnd": 1})
        fg_ok = lambda info: None

        # 运行中：拒绝并发启动、拒绝热重载、可 stop_task
        with tempfile.TemporaryDirectory() as td:
            troot = Path(td)
            (troot / "resource" / "pipeline").mkdir(parents=True)
            (troot / "resource" / "pipeline" / "a.json").write_text("{}", encoding="utf-8")
            (troot / "agent").mkdir()
            ft = _FakeTasker(block=True)
            with mock.patch.object(runner, "_create_session", return_value=(object(), ft, {"h": _FakeHandler(True)})), \
                 mock.patch.object(self.tr, "_WATCHDOG_POLL_S", 0.02):
                st0 = runner.start_task(troot, self.iface, self.cfg, {"task": "demo_task", "timeout_seconds": 30},
                                        maapetit_running=False, connect_fn=connect_ok, require_fg_fn=fg_ok)
                self.assertTrue(st0["started"])
                self.assertTrue(started_ev.wait(timeout=2.0))
                self.assertEqual(runner.get_status(troot, log_limit=0)["state"], "running")
                with self.assertRaises(self.gb.BridgeError):
                    runner.start_task(troot, self.iface, self.cfg, {"task": "demo_task"},
                                      maapetit_running=False, connect_fn=connect_ok, require_fg_fn=fg_ok)
                with self.assertRaises(self.gb.BridgeError):
                    runner.reload_runtime(troot, lambda: self.iface)
                stopped = runner.stop_task(wait_seconds=2.0)
                self.assertTrue(stopped["stopped"])
                self.assertEqual(stopped["state"], "stopped")
                self.assertTrue(stopped["callbacks_settled"])

            # 队列 stop_on_error=True vs False
            ft_stop = _FakeTasker(outcomes=[False, True])
            with mock.patch.object(runner, "_create_session", return_value=(object(), ft_stop, {"h": _FakeHandler(True)})):
                runner.start_task_queue(troot, self.iface, self.cfg,
                                        {"items": ["demo_task", "second_task"], "stop_on_error": True},
                                        maapetit_running=False, connect_fn=connect_ok, require_fg_fn=fg_ok)
                runner._thread.join(timeout=2.0)
            self.assertEqual(len(ft_stop.calls), 1)
            self.assertEqual(runner.get_status(troot, log_limit=0)["state"], "failed")

            ft_cont = _FakeTasker(outcomes=[False, True])
            with mock.patch.object(runner, "_create_session", return_value=(object(), ft_cont, {"h": _FakeHandler(True)})):
                runner.start_task_queue(troot, self.iface, self.cfg,
                                        {"items": ["demo_task", "second_task"], "stop_on_error": False},
                                        maapetit_running=False, connect_fn=connect_ok, require_fg_fn=fg_ok)
                runner._thread.join(timeout=2.0)
            self.assertEqual(len(ft_cont.calls), 2)

            # 超时 + 未 settle 回调防悬垂引用
            never_ev = threading.Event()
            class _TimeoutTasker(_FakeTasker):
                def post_task(self, entry, ov):
                    return _WaitJob(never_ev, False)
                def post_stop(self):
                    self.stopped_called = True
                    ev = threading.Event()
                    ev.set()
                    return _WaitJob(ev, True)

            leaked_before = len(self.tr._LEAKED_REFS)
            t_vals = [100.0, 100.0, 100.0, 120.0, 120.0, 120.0]
            with mock.patch.object(runner, "_create_session", return_value=(object(), _TimeoutTasker(), {"h": _FakeHandler(False)})), \
                 mock.patch.object(self.tr, "CALLBACK_SETTLE_TIMEOUT_S", 0.02), \
                 mock.patch.object(self.tr, "_WATCHDOG_POLL_S", 0.01), \
                 mock.patch.object(self.tr.wall_time, "monotonic", side_effect=lambda: t_vals.pop(0) if len(t_vals) > 1 else t_vals[0]):
                runner.start_task(troot, self.iface, self.cfg, {"task": "demo_task", "timeout_seconds": 10},
                                  maapetit_running=False, connect_fn=connect_ok, require_fg_fn=fg_ok)
                runner._thread.join(timeout=2.0)
            st_to = runner.get_status(troot, log_limit=0)
            self.assertEqual(st_to["state"], "timed_out")
            self.assertFalse(st_to["callbacks_settled"])
            self.assertEqual(len(self.tr._LEAKED_REFS), leaked_before + 1)
            # 回调未 settle 时拒绝 reload_runtime（即使换新 runner 也会被 _LEAKED_REFS 拦住）。
            with self.assertRaises(self.gb.BridgeError):
                runner.reload_runtime(troot, lambda: self.iface)
            reload_runner = self.tr.ManagedTaskRunner()
            with self.assertRaises(self.gb.BridgeError):
                reload_runner.reload_runtime(troot, lambda: self.iface)
            self.tr._LEAKED_REFS.pop()
            with self.assertRaises(self.gb.BridgeError):
                runner.reload_runtime(troot, lambda: self.iface)

            # 热重载：损坏 JSON 拒绝且不清理缓存；合法 JSON 成功清理 agent/ 临时模块
            fake_mod = types.ModuleType("_tmp_agent_reload_probe")
            fake_py = troot / "agent" / "probe.py"
            fake_py.write_text("x = 1\n", encoding="utf-8")
            fake_mod.__file__ = str(fake_py)
            sys.modules["_tmp_agent_reload_probe"] = fake_mod
            try:
                (troot / "resource" / "pipeline" / "bad.json").write_text("{bad", encoding="utf-8")
                with self.assertRaises(self.gb.BridgeError):
                    reload_runner.reload_runtime(troot, lambda: self.iface)
                self.assertIn("_tmp_agent_reload_probe", sys.modules)

                (troot / "resource" / "pipeline" / "bad.json").unlink()
                rel = reload_runner.reload_runtime(troot, lambda: self.iface)
                self.assertNotIn("_tmp_agent_reload_probe", sys.modules)
                self.assertGreaterEqual(rel["reloaded_modules_count"], 1)
                self.assertEqual(rel["pipeline_files"], ["a.json"])
            finally:
                sys.modules.pop("_tmp_agent_reload_probe", None)

        # maapetit 运行中与非法 timeout 拒绝
        with self.assertRaises(self.gb.BridgeError):
            runner.start_task(ROOT, self.iface, self.cfg, {"task": "demo_task"},
                              maapetit_running=True, connect_fn=connect_ok, require_fg_fn=fg_ok)
        for bad_t in (True, 5, 99999, "30"):
            with self.assertRaises(self.gb.BridgeError):
                runner.start_task(ROOT, self.iface, self.cfg, {"task": "demo_task", "timeout_seconds": bad_t},
                                  maapetit_running=False, connect_fn=connect_ok, require_fg_fn=fg_ok)


class TestMcpWriteAndResources(unittest.TestCase):
    def setUp(self):
        self.mcp = _load_module("maapetit_mcp_write_test", ROOT / "ai" / "mcp_server.py")
        self.mcp.ALLOW_WRITE = True
        self.mcp.ALLOW_GAME_CONTROL = False

    def test_remove_reorder_batch_atomic_and_backup_restore(self):
        import tempfile

        iface = self.mcp.load_interface()
        public_tasks = [t["name"] for t in iface["tasks"] if self.mcp.visible(t)]
        t1, t2, t3 = public_tasks[0], public_tasks[1], public_tasks[2]
        init_cfg = {
            "version": 1,
            "settings": {"setupVersion": 1, "webServerEnabled": False},
            "globalOptionValues": {},
            "instances": [{"id": "i1", "name": "主力", "tasks": [
                {"id": "a", "taskName": t1, "enabled": True, "optionValues": {}, "expanded": False},
                {"id": "b", "taskName": t2, "enabled": False, "optionValues": {}, "expanded": False},
            ]}],
        }
        with tempfile.TemporaryDirectory() as td:
            troot = Path(td)
            cfg_p = troot / "config" / "mxu-MaaPetit.json"
            bak_p = troot / "config" / "ai-backups"
            cfg_p.parent.mkdir(parents=True)
            cfg_p.write_text(json.dumps(init_cfg, ensure_ascii=False), encoding="utf-8")

            with mock.patch.object(self.mcp, "ROOT", troot), \
                 mock.patch.object(self.mcp, "CONFIG", cfg_p), \
                 mock.patch.object(self.mcp, "BACKUPS", bak_p), \
                 mock.patch.object(self.mcp, "load_interface", return_value=iface), \
                 mock.patch.object(self.mcp, "running", return_value=False):
                # reorder 正常 & 拒绝缺项/重复/未知项
                self.mcp.reorder_tasks({"page": "主力", "tasks": [t2, t1]})
                cur = [x["taskName"] for x in self.mcp.load_config()["instances"][0]["tasks"]]
                self.assertEqual(cur, [t2, t1])
                for bad_order in ([t1], [t1, t1], [t1, t2, "no_such"]):
                    with self.assertRaises(self.mcp.ToolError):
                        self.mcp.reorder_tasks({"page": "主力", "tasks": bad_order})

                # remove_task
                self.mcp.remove_task({"page": "主力", "task": t2})
                self.assertEqual([x["taskName"] for x in self.mcp.load_config()["instances"][0]["tasks"]], [t1])

                # apply_task_config_batch 原子失败回滚（零写入、零新增备份）
                before_bytes = cfg_p.read_bytes()
                before_baks = self.mcp.list_config_backups({})["count"]
                with self.assertRaises(self.mcp.ToolError):
                    self.mcp.apply_task_config_batch({"page": "主力", "operations": [
                        {"op": "add", "task": t3},
                        {"op": "enable", "task": "nonexistent_xyz", "enabled": True},
                    ]})
                self.assertEqual(cfg_p.read_bytes(), before_bytes)
                self.assertEqual(self.mcp.list_config_backups({})["count"], before_baks)

                # apply_task_config_batch 成功仅生成 1 份备份
                bres = self.mcp.apply_task_config_batch({"page": "主力", "operations": [
                    {"op": "add", "task": t3},
                    {"op": "enable", "task": t1, "enabled": False},
                    {"op": "game_key", "option": "GameKey_Skip", "value": "f"},
                ]})
                self.assertEqual(bres["applied_count"], 3)
                self.assertEqual(self.mcp.list_config_backups({})["count"], before_baks + 1)

                # restore_config_backup 路径穿越拦截 + 结构校验 + 正常恢复
                for bad_name in ("../mxu-MaaPetit.json", "foo.json", "mxu-MaaPetit-20261205-010203-zzzzzz.json"):
                    with self.assertRaises(self.mcp.ToolError):
                        self.mcp.restore_config_backup({"backup_name": bad_name})
                bad_schema_name = "mxu-MaaPetit-20261205-000001-deadbe.json"
                (bak_p / bad_schema_name).write_text("{}", encoding="utf-8")
                with self.assertRaises(self.mcp.ToolError):
                    self.mcp.restore_config_backup({"backup_name": bad_schema_name})
                (bak_p / bad_schema_name).unlink()

                # 隐藏 / developer_only 任务拒绝写入选项
                hidden_tasks = [t["name"] for t in iface["tasks"] if not self.mcp.visible(t)]
                if hidden_tasks:
                    with self.assertRaises(self.mcp.ToolError):
                        self.mcp._apply_option(init_cfg["instances"][0], iface, hidden_tasks[0], "any_opt", "x")
                baks = self.mcp.list_config_backups({})["items"]
                oldest_bak = baks[-1]["name"]
                rres = self.mcp.restore_config_backup({"backup_name": oldest_bak})
                self.assertEqual(rres["restored_from"], oldest_bak)
                self.assertTrue(rres["previous_config_backup"])
                restored_names = [x["taskName"] for x in self.mcp.load_config()["instances"][0]["tasks"]]
                self.assertEqual(restored_names, [t1, t2])

    def test_resources_list_and_read(self):
        init = self.mcp.handle({"method": "initialize"})
        self.assertIn("resources", init["capabilities"])
        rlist = self.mcp.handle({"method": "resources/list"})["resources"]
        uris = {r["uri"] for r in rlist}
        self.assertEqual(uris, {"maapetit://status", "maapetit://tasks", "maapetit://manual"})
        for uri in uris:
            out = self.mcp.handle({"method": "resources/read", "params": {"uri": uri}})
            self.assertEqual(out["contents"][0]["uri"], uri)
            self.assertIsInstance(out["contents"][0]["text"], str)
        with self.assertRaises(LookupError):
            self.mcp.handle({"method": "resources/read", "params": {"uri": "maapetit://unknown"}})


class TestDiagnosticsAndProbes(unittest.TestCase):
    def setUp(self):
        self.gb = _load_module("game_bridge", ROOT / "ai" / "game_bridge.py")
        self.diag = _load_module("ai.diagnostics", ROOT / "ai" / "diagnostics.py")
        self.mcp = _load_module("maapetit_mcp_diag_test", ROOT / "ai" / "mcp_server.py")

    def test_read_recent_logs_dedup_and_uid_redaction_and_snapshots(self):
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            troot = Path(td)
            dbg = troot / "debug"
            (dbg / "on_error").mkdir(parents=True)
            log_lines = [
                '[2026-12-05 03:00:01.000][DBG][AgentClient.cpp] handle_context_run_task enter MaaPetit_Daily_Message {"Node.Action.Starting":"开始巡河 UID:123456789"}',
                '[2026-12-05 03:00:01.050][INF][EventDispatcher] MaaPetit_Daily_Message {"Node.Action.Starting":"开始巡河 UID:123456789"}',
                '[2026-12-05 03:00:02.000][DBG][AgentClient.cpp] handle_context_run_task leave MaaPetit_Daily_Message',
                '[2026-12-05 03:00:03.000][ERR][Runner] 失败 UID 987654321',
                '[2026-12-05 03:00:04.000][DBG][OCRer.cpp] MaaPetit_Daily_OCR [all_results_=[]] ',
                '[2026-12-05 03:00:05.000][DBG][OCRer.cpp] MaaPetit_Daily_OCR [all_results_=[{"box":[1,2,3,4],"score":0.99,"text":"UID:555666"}]] ',
            ]
            (dbg / "maafw.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

            msg_res = self.diag.read_recent_logs(troot, {"source": "messages", "limit": 10})
            self.assertEqual(msg_res["count"], 2)
            self.assertIn("UID:<redacted>", msg_res["lines"][0])
            self.assertNotIn("123456789", msg_res["lines"][0])
            self.assertNotIn("987654321", msg_res["lines"][1])

            ocr_res = self.diag.read_recent_logs(troot, {"source": "ocr", "limit": 10})
            self.assertEqual(ocr_res["count"], 1)
            self.assertIn("UID:<redacted>", ocr_res["lines"][0])
            self.assertNotIn("555666", ocr_res["lines"][0])

            (dbg / "on_error" / "shot1.png").write_bytes(b"\x89PNG\r\n\x1a\n")
            (dbg / "on_error" / "shot1.json").write_text(
                json.dumps({"reason": "fail UID:111222", "node": "N1", "phase": "p1"}, ensure_ascii=False),
                encoding="utf-8",
            )
            snaps = self.diag.list_error_snapshots(troot, {"folder": "on_error", "limit": 5})
            self.assertEqual(snaps["count"], 1)
            self.assertEqual(snaps["items"][0]["meta"]["reason"], "fail UID:<redacted>")

    def test_verify_runtime_health(self):
        health = self.diag.verify_runtime_health(ROOT, self.mcp.load_interface, self.mcp.load_config)
        self.assertTrue(health["healthy"])
        self.assertTrue(health["templates"]["all_present"])
        self.assertEqual(health["templates"]["total"], 8)
        self.assertTrue(health["telemetry"]["all_disabled"])
        self.assertEqual(health["pipelines"]["errors"], [])
        self.assertIn("maapetit.river_fishing", health["agent_registry"]["declared_actions"])

    def test_sample_colors_match_template_and_detect_game_state(self):
        try:
            import cv2
            import numpy as np
        except ModuleNotFoundError:
            self.skipTest("cv2/numpy not installed")

        # 构造含暖米白对话气泡与中央输入弹窗的 1280×720 合成帧，并贴入真实 interact_f 模板。
        frame = np.full((720, 1280, 3), (30, 140, 75), dtype=np.uint8)
        frame[535:680, 360:920] = (212, 234, 236)
        frame[590:610, 420:760] = (40, 50, 70)
        frame[220:430, 410:870] = (205, 228, 238)
        tpl_path = ROOT / "resource" / "image" / "exploration" / "interact_f.png"
        tpl = cv2.imdecode(np.fromfile(str(tpl_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        th, tw = tpl.shape[:2]
        frame[120 : 120 + th, 150 : 150 + tw] = tpl

        loader = lambda _r, _p=None, tag="": (frame, "memory://synthetic")
        col = self.diag.sample_region_colors(ROOT, {"roi": [360, 535, 100, 40]}, loader)
        self.assertGreater(col["cream_bubble_ratio"], 0.99)
        self.assertEqual(col["bgr"]["p50"], [212.0, 234.0, 236.0])

        with self.assertRaises(self.gb.BridgeError):
            self.diag.match_template_region(ROOT, {"template": "../pipeline/common.json"}, loader)
        mres = self.diag.match_template_region(
            ROOT, {"template": "exploration/interact_f.png", "roi": [100, 100, 200, 200]}, loader
        )
        self.assertGreater(mres["cc_score"], 0.98)
        self.assertGreater(mres["sq_score"], 0.98)
        self.assertEqual(mres["box"], [150, 120, tw, th])

        state = self.diag.detect_game_state(ROOT, {}, loader)
        self.assertTrue(state["has_dialogue_bubble"])
        self.assertTrue(state["has_text_input_modal"])
        self.assertIn("ocean", state)
        self.assertIn("river", state)
        # 回归：ai.diagnostics 与 agent/diagnostics.py 在同进程中共存不互相遮蔽。
        from diagnostics import FailureEvidence
        self.assertIsNotNone(FailureEvidence)

    def test_uid_redaction_extended_and_offline_masking(self):
        self.assertEqual(
            self.diag.redact_uid('UID:123456 {"uid":"987654321","uid":654321} CN:11223344 ok:42'),
            'UID:<redacted> {"uid":"<redacted>","uid":"<redacted>"} CN:<redacted> ok:42',
        )
        self.assertTrue(self.diag._is_uid_corner_hit("123456789", [1120, 692, 90, 18]))
        self.assertTrue(self.diag._is_uid_corner_hit("UID", [1050, 690, 35, 18]))
        self.assertFalse(self.diag._is_uid_corner_hit("123456789", [400, 300, 90, 18]))
        self.assertFalse(self.diag._is_uid_corner_hit("确定", [1120, 692, 40, 18]))

        try:
            import cv2
            import numpy as np
        except ModuleNotFoundError:
            self.skipTest("cv2/numpy not installed")
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            troot = Path(td)
            raw = np.full((720, 1280, 3), (240, 240, 240), dtype=np.uint8)
            shot = troot / "shot.png"
            ok, buf = cv2.imencode(".png", raw)
            self.assertTrue(ok)
            shot.write_bytes(buf.tobytes())
            loaded, _ = self.gb.load_frame_for_inspection(troot, "shot.png")
            self.assertEqual(tuple(int(v) for v in loaded[710, 1260]), (24, 24, 24))
            self.assertEqual(tuple(int(v) for v in loaded[100, 100]), (240, 240, 240))


class TestGuiControlBridgeAndJsonlLogs(unittest.TestCase):
    def setUp(self):
        self.mcp = _load_module("maapetit_mcp_bridge_test", ROOT / "ai" / "mcp_server.py")
        self.gc = _load_module("ai.gui_client", ROOT / "ai" / "gui_client.py")
        self.diag = _load_module("ai.diagnostics", ROOT / "ai" / "diagnostics.py")
        self.gb = _load_module("game_bridge", ROOT / "ai" / "game_bridge.py")
        _load_module("override_builder", ROOT / "ai" / "override_builder.py")
        self.tr = _load_module("task_runner", ROOT / "ai" / "task_runner.py")

    def _start_mock_bridge(self, token: str, initial_cfg: dict):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import threading

        state = {
            "config": json.loads(json.dumps(initial_cfg)),
            "requests": [],
            "reload_conflict": False,
            "echo_token_error": False,
            "active_ids": ["i1"],
            "agent_pids": [43210],
        }

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def _send(self, code: int, obj: dict):
                raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _handle_req(self, method: str):
                port = self.server.server_address[1]
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length else None
                state["requests"].append({
                    "method": method, "path": self.path,
                    "auth": self.headers.get("Authorization"),
                    "host": self.headers.get("Host"),
                    "origin": self.headers.get("Origin"),
                    "body": body,
                })
                if self.headers.get("Origin") is not None:
                    return self._send(403, {"ok": False, "error": "cross-origin request rejected"})
                if self.headers.get("Host") != f"127.0.0.1:{port}":
                    return self._send(403, {"ok": False, "error": "invalid host header"})
                if self.headers.get("Authorization") != f"Bearer {token}":
                    return self._send(401, {"ok": False, "error": f"unauthorized token={token}"})
                if state["echo_token_error"]:
                    return self._send(500, {"ok": False, "error": f"boom Bearer {token} leak"})

                if method == "GET" and self.path == "/mcp/v1/status":
                    return self._send(200, {"ok": True, "data": {
                        "pid": 9999, "app_version": "2.7.1-maapetit.8", "interface_version": "0.1.8",
                        "base_path": str(ROOT), "data_path": str(ROOT),
                        "active_running_instances": list(state["active_ids"]),
                        "instances": [{
                            "id": "i1", "name": "主力", "is_running": bool(state["active_ids"]),
                            "connected": True, "resource_loaded": True,
                            "agent_pids": list(state["agent_pids"]), "overall_status": "running",
                            "current_task_index": 0, "pending_task_ids": [], "statuses": {},
                        }],
                    }})
                if method == "GET" and self.path == "/mcp/v1/config":
                    return self._send(200, {"ok": True, "data": {"config": state["config"]}})
                if method == "PUT" and self.path == "/mcp/v1/config":
                    state["config"] = body["config"]
                    return self._send(200, {"ok": True, "data": {
                        "saved": True, "instance_count": len(body["config"].get("instances", [])),
                    }})
                if method == "POST" and self.path == "/mcp/v1/tasks/start":
                    return self._send(200, {"ok": True, "data": {
                        "instance_id": body.get("instance_id", "i1"), "page_name": body.get("page_name", "主力"),
                        "task_ids": [101], "agent_pids": [50001],
                        "entries": [t["entry"] for t in body["tasks"]],
                        "reloaded_resources": bool(body.get("reload_resources", False)),
                    }})
                if method == "POST" and self.path == "/mcp/v1/tasks/stop":
                    return self._send(200, {"ok": True, "data": {
                        "stopped_instances": ["i1"], "was_running": True, "still_running": [],
                    }})
                if method == "POST" and self.path == "/mcp/v1/tasks/restart":
                    return self._send(200, {"ok": True, "data": {
                        "stopped_previous": True,
                        "instance_id": body.get("instance_id", "i1"), "page_name": body.get("page_name", "主力"),
                        "task_ids": [201], "agent_pids": [50002],
                        "entries": [t["entry"] for t in body["tasks"]],
                        "reloaded_resources": bool(body.get("reload_resources", False)),
                    }})
                if method == "POST" and self.path == "/mcp/v1/resources/reload":
                    if state["reload_conflict"]:
                        return self._send(409, {"ok": False, "error": "任务运行中，请先停止任务后再重载资源"})
                    return self._send(200, {"ok": True, "data": {
                        "interface_version": "0.1.8", "reloaded_instances": ["i1"],
                    }})
                return self._send(404, {"ok": False, "error": "not found"})

            def do_GET(self): self._handle_req("GET")
            def do_PUT(self): self._handle_req("PUT")
            def do_POST(self): self._handle_req("POST")

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        return srv, srv.server_address[1], state

    def test_discover_control_validation_and_token_scrubbing_and_proxy_bypass(self):
        import os, tempfile

        token = "a1b2c3d4" * 8
        with tempfile.TemporaryDirectory() as td:
            troot = Path(td)
            cfg_dir = troot / "config"
            cfg_dir.mkdir(parents=True)
            ctrl_p = cfg_dir / ".mcp-control.json"
            self.assertIsNone(self.gc.discover_control(troot))

            bad_cases = [
                {"version": 2, "pid": 1, "host": "127.0.0.1", "port": 1234, "token": token},
                {"version": 1, "pid": 1, "host": "0.0.0.0", "port": 1234, "token": token},
                {"version": 1, "pid": 1, "host": "127.0.0.1", "port": 70000, "token": token},
                {"version": 1, "pid": 1, "host": "127.0.0.1", "port": True, "token": token},
                {"version": 1, "pid": 0, "host": "127.0.0.1", "port": 1234, "token": token},
                {"version": 1, "pid": 1, "host": "127.0.0.1", "port": 1234, "token": token.upper()},
                {"version": 1, "pid": 1, "host": "127.0.0.1", "port": 1234, "token": "short"},
            ]
            for bad in bad_cases:
                ctrl_p.write_text(json.dumps(bad), encoding="utf-8")
                self.assertIsNone(self.gc.discover_control(troot), bad)

            srv, port, state = self._start_mock_bridge(token, {"settings": {}, "instances": []})
            try:
                ctrl_p.write_text(json.dumps({
                    "version": 1, "pid": 9999, "host": "127.0.0.1", "port": port, "token": token,
                }), encoding="utf-8")
                # 即使配置了不可达 HTTP_PROXY / HTTPS_PROXY，也必须绕过代理直连 127.0.0.1。
                with mock.patch.dict(os.environ, {
                    "HTTP_PROXY": "http://127.0.0.1:9", "HTTPS_PROXY": "http://127.0.0.1:9",
                    "http_proxy": "http://127.0.0.1:9", "https_proxy": "http://127.0.0.1:9",
                }):
                    st = self.gc.get_status(troot)
                self.assertEqual(st["pid"], 9999)
                req0 = state["requests"][0]
                self.assertEqual(req0["auth"], f"Bearer {token}")
                self.assertEqual(req0["host"], f"127.0.0.1:{port}")
                self.assertIsNone(req0["origin"])

                # 服务端错误体故意回显 token 时，异常消息绝不包含 token。
                state["echo_token_error"] = True
                with self.assertRaises(self.gc.GuiBridgeError) as ctx:
                    self.gc.get_status(troot)
                self.assertNotIn(token, str(ctx.exception))
                self.assertIn("<redacted>", str(ctx.exception))
            finally:
                srv.shutdown()
                srv.server_close()

    def test_mcp_routes_through_gui_bridge_and_rejects_when_unavailable(self):
        import tempfile

        iface = self.mcp.load_interface()
        public_tasks = [t["name"] for t in iface["tasks"] if self.mcp.visible(t)]
        t1, t2, t3 = public_tasks[0], public_tasks[1], public_tasks[2]
        init_cfg = {
            "version": 1,
            "settings": {"setupVersion": 1, "webServerEnabled": False},
            "globalOptionValues": {},
            "instances": [{"id": "i1", "name": "主力", "tasks": [
                {"id": "pre", "taskName": "__MXU_PRETASK__start_game", "enabled": True, "optionValues": {}, "expanded": False},
                {"id": "a", "taskName": t1, "enabled": True, "optionValues": {}, "expanded": False},
                {"id": "b", "taskName": t2, "enabled": False, "optionValues": {}, "expanded": False},
            ]}],
        }
        token = "0123456789abcdef" * 4
        with tempfile.TemporaryDirectory() as td:
            troot = Path(td)
            cfg_p = troot / "config" / "mxu-MaaPetit.json"
            bak_p = troot / "config" / "ai-backups"
            msg_dir = troot / "debug" / "messages"
            (troot / "resource" / "pipeline").mkdir(parents=True)
            (troot / "resource" / "pipeline" / "common.json").write_text("{}", encoding="utf-8")
            (troot / "agent").mkdir()
            cfg_p.parent.mkdir(parents=True)
            msg_dir.mkdir(parents=True)
            cfg_p.write_text(json.dumps(init_cfg, ensure_ascii=False), encoding="utf-8")
            (msg_dir / "20261205-43210.log").write_text("\n".join([
                json.dumps({"timestamp": "2026-12-05T13:40:01.000+08:00", "pid": 43210, "action": "MaaPetit_RiverFishing",
                            "message": '抛竿命中 UID:123456 {"uid":"998877"} CN:556677', "display": True}, ensure_ascii=False),
                json.dumps({"timestamp": "2026-12-05T13:40:02.000+08:00", "pid": 43210, "action": "MaaPetit_RiverFishing",
                            "message": '抛竿命中 UID:123456 {"uid":"998877"} CN:556677', "display": True}, ensure_ascii=False),
            ]) + "\n", encoding="utf-8")

            self.mcp.ALLOW_WRITE = True
            self.mcp.ALLOW_GAME_CONTROL = True
            with mock.patch.object(self.mcp, "ROOT", troot), \
                 mock.patch.object(self.mcp, "CONFIG", cfg_p), \
                 mock.patch.object(self.mcp, "BACKUPS", bak_p), \
                 mock.patch.object(self.mcp, "load_interface", return_value=iface), \
                 mock.patch.object(self.mcp, "running", return_value=True):
                # 1. 客户端运行但桥不可达 → 安全拒绝
                st_off = self.mcp.get_setup_status({})
                self.assertFalse(st_off["gui_bridge_available"])
                self.assertFalse(st_off["can_write"])
                with self.assertRaises(self.mcp.ToolError):
                    self.mcp.set_task_enabled({"page": "主力", "task": t1, "enabled": False})
                with self.assertRaises(self.mcp.ToolError):
                    self.mcp.tool_restart_task({})

                # 2. 启动 mock 桥 → 写入与控制全部热路由
                srv, port, state = self._start_mock_bridge(token, init_cfg)
                try:
                    (troot / "config" / ".mcp-control.json").write_text(json.dumps({
                        "version": 1, "pid": 9999, "host": "127.0.0.1", "port": port, "token": token,
                    }), encoding="utf-8")
                    st_on = self.mcp.get_setup_status({})
                    self.assertTrue(st_on["gui_bridge_available"])
                    self.assertEqual(st_on["gui_running_instances"], ["i1"])
                    self.assertTrue(st_on["can_write"])

                    # 热写 set_task_enabled + apply_task_config_batch（均生成本地备份）
                    en_res = self.mcp.set_task_enabled({"page": "主力", "task": t2, "enabled": True})
                    self.assertEqual(en_res["applied_via"], "gui_bridge")
                    self.assertTrue(en_res["backup"])
                    b_res = self.mcp.apply_task_config_batch({"page": "主力", "operations": [
                        {"op": "add", "task": t3},
                        {"op": "enable", "task": t2, "enabled": False},
                    ]})
                    self.assertEqual(b_res["applied_via"], "gui_bridge")
                    self.assertEqual(self.mcp.list_config_backups({})["count"], 2)

                    # get_task_status 附带 gui_instances 与按 agent_pid 读取的脱敏去重 JSONL 日志
                    ts = self.mcp.tool_get_task_status({"log_limit": 5})
                    self.assertEqual(ts["mode"], "gui_bridge")
                    self.assertEqual(ts["active_running_instances"], ["i1"])
                    self.assertEqual(len(ts["recent_logs"]), 1)
                    self.assertNotIn("123456", ts["recent_logs"][0])
                    self.assertNotIn("998877", ts["recent_logs"][0])
                    self.assertNotIn("556677", ts["recent_logs"][0])
                    self.assertIn("UID:<redacted>", ts["recent_logs"][0])
                    self.assertIn("CN:<redacted>", ts["recent_logs"][0])

                    # start_task / stop_task / restart_task（省略 task 自动取已勾选公开任务，跳过 __MXU_PRETASK__*）
                    s_res = self.mcp.tool_start_task({"task": t1, "reload_resources": True})
                    self.assertEqual(s_res["mode"], "gui_bridge")
                    self.assertTrue(s_res["reloaded_resources"])

                    sp_res = self.mcp.tool_stop_task({"page": "主力", "wait_seconds": 3.0})
                    self.assertEqual(sp_res["mode"], "gui_bridge")
                    self.assertTrue(sp_res["was_running"])

                    rs_res = self.mcp.tool_restart_task({"wait_seconds": 4.0})
                    self.assertEqual(rs_res["mode"], "gui_bridge")
                    self.assertTrue(rs_res["stopped_previous"])
                    restart_reqs = [r for r in state["requests"] if r["path"] == "/mcp/v1/tasks/restart"]
                    sent_names = [t["name"] for t in restart_reqs[-1]["body"]["tasks"]]
                    self.assertEqual(sent_names, [t1, t3])
                    self.assertNotIn("__MXU_PRETASK__start_game", sent_names)

                    # reload_runtime：空闲成功，409 冲突抛 ToolError
                    rl_ok = self.mcp.tool_reload_runtime({})
                    self.assertEqual(rl_ok["mode"], "gui_bridge")
                    self.assertEqual(rl_ok["gui"]["reloaded_instances"], ["i1"])
                    state["reload_conflict"] = True
                    with self.assertRaises(self.mcp.ToolError):
                        self.mcp.tool_reload_runtime({})

                    # 全部发往桥的请求均无 Origin 且 Host 严格一致
                    self.assertTrue(all(r["origin"] is None for r in state["requests"]))
                    self.assertTrue(all(r["host"] == f"127.0.0.1:{port}" for r in state["requests"]))
                finally:
                    srv.shutdown()
                    srv.server_close()

    def test_read_recent_logs_messages_jsonl_fallback_to_maafw(self):
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            troot = Path(td)
            dbg = troot / "debug"
            (dbg / "messages").mkdir(parents=True)
            (dbg / "maafw.log").write_text(
                '[2026-12-05 03:00:01.000][DBG][AgentClient.cpp] handle_context_run_task enter MaaPetit_Daily_Message {"Node.Action.Starting":"回退消息 UID:777888"}\n',
                encoding="utf-8",
            )
            # 空 debug/messages/ 目录时自动回退 maafw.log
            fb = self.diag.read_recent_logs(troot, {"source": "messages", "limit": 10})
            self.assertEqual(fb["count"], 1)
            self.assertIn("回退消息 UID:<redacted>", fb["lines"][0])

            # 写入 JSONL 后优先读取 debug/messages/*.log，并支持按 pid 过滤与 UID/"uid"/CN: 脱敏
            (dbg / "messages" / "20261205-111.log").write_text(
                json.dumps({"timestamp": "2026-12-05T13:00:00.000+08:00", "pid": 111, "action": "ActA",
                            "message": '事件A UID:111 {"uid":"222"} CN:333', "display": False}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            (dbg / "messages" / "20261205-222.log").write_text(
                json.dumps({"timestamp": "2026-12-05T13:01:00.000+08:00", "pid": 222, "action": "ActB",
                            "message": "事件B CN:444", "display": True}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            r_pid = self.diag.read_recent_logs(troot, {"source": "messages", "pid": 111})
            self.assertEqual(r_pid["origin"], "messages_jsonl")
            self.assertEqual(r_pid["count"], 1)
            self.assertIn("[ActA]", r_pid["lines"][0])
            self.assertIn("UID:<redacted>", r_pid["lines"][0])
            self.assertIn('"uid":"<redacted>"', r_pid["lines"][0])
            self.assertIn("CN:<redacted>", r_pid["lines"][0])
            self.assertNotIn("111", r_pid["lines"][0])
            self.assertNotIn("222", r_pid["lines"][0])
            self.assertNotIn("333", r_pid["lines"][0])

            r_miss = self.diag.read_recent_logs(troot, {"source": "messages", "pid": 999999})
            self.assertFalse(r_miss["exists"])
            self.assertEqual(r_miss["count"], 0)

    def test_gui_client_blocks_redirects_and_pid_mismatch(self):
        import http.server, tempfile, threading

        token = "a" * 64
        sink_hits = []

        class _SinkHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                sink_hits.append(self.headers.get("Authorization"))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"ok":true,"data":{"pid":4321}}')
            def log_message(self, *_a):
                pass

        sink = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _SinkHandler)
        sink_port = sink.server_address[1]
        mode = {"kind": "redirect"}

        class _RedirHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if mode["kind"] == "redirect":
                    self.send_response(302)
                    self.send_header("Location", f"http://127.0.0.1:{sink_port}/mcp/v1/status")
                    self.end_headers()
                else:
                    body = json.dumps({"ok": True, "data": {"pid": 9999}}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
            def log_message(self, *_a):
                pass

        front = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RedirHandler)
        front_port = front.server_address[1]
        ts = threading.Thread(target=sink.serve_forever, daemon=True)
        tf = threading.Thread(target=front.serve_forever, daemon=True)
        ts.start()
        tf.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                troot = Path(td)
                (troot / "config").mkdir()
                (troot / "config" / ".mcp-control.json").write_text(
                    json.dumps({"version": 1, "pid": 4321, "host": "127.0.0.1", "port": front_port, "token": token}),
                    encoding="utf-8",
                )
                with self.assertRaises(self.gc.GuiBridgeError) as ctx:
                    self.gc.get_status(troot)
                self.assertEqual(ctx.exception.status_code, 302)
                self.assertEqual(sink_hits, [])
                self.assertNotIn(token, str(ctx.exception))

                mode["kind"] = "wrong_pid"
                with self.assertRaises(self.gc.GuiBridgeUnavailable):
                    self.gc.get_status(troot)
                self.assertIsNone(self.gc.probe_status(troot))
        finally:
            front.shutdown()
            front.server_close()
            sink.shutdown()
            sink.server_close()

    def test_loop_settings_and_virtual_goto_mcp_tools_and_bridge_routing(self):
        import tempfile

        iface = self.mcp.load_interface()
        vis_tasks = [t["name"] for t in iface["tasks"] if self.mcp.visible(t) and t.get("entry")]
        t1, t2 = vis_tasks[0], vis_tasks[1]
        token = "b" * 64

        with tempfile.TemporaryDirectory() as td:
            troot = Path(td)
            cfg_p = troot / "config" / "mxu-MaaPetit.json"
            bak_p = troot / "config" / "ai-backups"
            cfg_p.parent.mkdir(parents=True)
            init_cfg = {
                "settings": {"setupVersion": 1},
                "globalOptionValues": {},
                "instances": [{
                    "id": "i1", "name": "主力",
                    "tasks": [
                        {"id": "p0", "taskName": "__MXU_PRETASK__start_game", "enabled": True, "optionValues": {}},
                        {"id": "a1", "taskName": t1, "enabled": True, "optionValues": {}},
                        {"id": "a2", "taskName": t2, "enabled": True, "optionValues": {}},
                    ],
                }],
            }
            cfg_p.write_text(json.dumps(init_cfg, ensure_ascii=False), encoding="utf-8")

            self.mcp.ALLOW_WRITE = True
            self.mcp.ALLOW_GAME_CONTROL = True
            with mock.patch.object(self.mcp, "ROOT", troot), \
                 mock.patch.object(self.mcp, "CONFIG", cfg_p), \
                 mock.patch.object(self.mcp, "BACKUPS", bak_p), \
                 mock.patch.object(self.mcp, "load_interface", return_value=iface), \
                 mock.patch.object(self.mcp, "running", return_value=False):
                # 1. 离线 set_page_loop（省略 page 自动取首实例）+ 越界拦截
                lp = self.mcp.set_page_loop({"enabled": True, "count": 3, "interval_secs": 15, "stop_on_error": True})
                self.assertEqual(lp["loop_settings"], {"enabled": True, "count": 3, "intervalSecs": 15, "stopOnError": True})
                saved = json.loads(cfg_p.read_text(encoding="utf-8"))
                self.assertEqual(saved["instances"][0]["loopSettings"]["count"], 3)
                with self.assertRaises(self.mcp.ToolError):
                    self.mcp.set_page_loop({"enabled": True, "count": 1000})

                # 2. 添加并配置多个 __MXU_GOTO__：落盘必须为前端标准 __MXU_GOTO_OPTION__ input 包装结构
                g1 = self.mcp.add_task({"page": "主力", "task": "__MXU_GOTO__", "target_step": 1, "max_jumps": 2, "wait_seconds": 3})
                g2 = self.mcp.add_task({"page": "主力", "task": "__MXU_GOTO__", "target_task_id": "a2", "max_jumps": 1, "wait_seconds": 0.5})
                self.assertNotEqual(g1["id"], g2["id"])
                self.assertEqual(g1["params"]["wait_seconds"], 3.0)
                self.assertEqual(g1["optionValues"], {
                    "__MXU_GOTO_OPTION__": {
                        "type": "input",
                        "values": {"target_step": "1", "target_task_id": "", "max_jumps": "2", "wait_seconds": "3"},
                    }
                })
                upd = self.mcp.set_task_option({"page": "主力", "task": "__MXU_GOTO__", "task_id": g1["id"], "option": "max_jumps", "value": 4})
                self.assertEqual(upd["stored"], 4)
                self.assertEqual(upd["optionValues"]["__MXU_GOTO_OPTION__"]["values"]["max_jumps"], "4")
                saved_dual = json.loads(cfg_p.read_text(encoding="utf-8"))
                saved_g1 = next(it for it in saved_dual["instances"][0]["tasks"] if it["id"] == g1["id"])
                saved_g2 = next(it for it in saved_dual["instances"][0]["tasks"] if it["id"] == g2["id"])
                self.assertEqual(saved_g1["optionValues"]["__MXU_GOTO_OPTION__"]["type"], "input")
                self.assertEqual(saved_g1["optionValues"]["__MXU_GOTO_OPTION__"]["values"]["max_jumps"], "4")
                self.assertEqual(saved_g2["optionValues"]["__MXU_GOTO_OPTION__"]["values"]["target_task_id"], "a2")
                self.assertEqual(saved_g2["optionValues"]["__MXU_GOTO_OPTION__"]["values"]["wait_seconds"], "0.5")

                # 校验 get_task_options Schema 含 task_id、get_setup_status 含任务 id 与 loop_settings
                tool_defs = {t["name"]: t for t in self.mcp.handle({"method": "tools/list"})["tools"]}
                self.assertIn("task_id", tool_defs["get_task_options"]["inputSchema"]["properties"])
                st_meta = self.mcp.get_setup_status({})
                self.assertEqual(st_meta["pages"][0]["loop_settings"]["count"], 3)
                self.assertEqual(st_meta["pages"][0]["tasks"][1]["id"], "a1")

                # 同页双 Goto 按 task_id 与隐式顺序各自独立解析（不串用第 1 条参数）
                inst_dual = saved_dual["instances"][0]
                gui_by_id = self.mcp._build_gui_tasks(
                    iface, saved_dual, [{"task": "__MXU_GOTO__", "id": g2["id"]}],
                    default_page="主力", inst_obj=inst_dual,
                )
                self.assertEqual(gui_by_id[0]["id"], g2["id"])
                self.assertEqual(gui_by_id[0]["pipeline_override"]["target_task_id"], "a2")
                self.assertEqual(gui_by_id[0]["pipeline_override"]["max_jumps"], 1)
                gui_pair = self.mcp._build_gui_tasks(
                    iface, saved_dual, ["__MXU_GOTO__", "__MXU_GOTO__"],
                    default_page="主力", inst_obj=inst_dual,
                )
                self.assertEqual([x["id"] for x in gui_pair], [g1["id"], g2["id"]])
                self.assertEqual(gui_pair[0]["pipeline_override"]["max_jumps"], 4)
                self.assertEqual(gui_pair[1]["pipeline_override"]["target_task_id"], "a2")
                tr_mod = self.mcp._import_ai("task_runner")
                prep_pair = tr_mod.ManagedTaskRunner()._prepare_items(
                    iface, saved_dual, ["__MXU_GOTO__", "__MXU_GOTO__"], (60, 5, 300), default_page="主力",
                )
                self.assertEqual([x["id"] for x in prep_pair], [g1["id"], g2["id"]])
                self.assertEqual(prep_pair[0]["override"]["max_jumps"], 4)
                self.assertEqual(prep_pair[1]["override"]["target_task_id"], "a2")
                # 兼容旧扁平 optionValues 读取
                self.assertEqual(
                    tr_mod.extract_saved_goto_params({"target_step": 2, "target_task_id": "a1", "max_jumps": 7, "wait_seconds": 1.5}),
                    {"target_step": 2, "target_task_id": "a1", "max_jumps": 7, "wait_seconds": 1.5},
                )

                opts = self.mcp.get_task_options({"task": "__MXU_GOTO__", "page": "主力", "task_id": g1["id"]})
                self.assertEqual(opts["current"]["max_jumps"], 4)
                opts2 = self.mcp.get_task_options({"task": "__MXU_GOTO__", "page": "主力", "task_id": g2["id"]})
                self.assertEqual(opts2["current"]["target_task_id"], "a2")
                with self.assertRaises(self.mcp.ToolError):
                    self.mcp.set_task_option({"page": "主力", "task": "__MXU_GOTO__", "option": "target_step", "value": 99})
                bres = self.mcp.apply_task_config_batch({"page": "主力", "operations": [
                    {"op": "loop", "enabled": True, "count": 5, "interval_secs": 20, "stop_on_error": False},
                    {"op": "remove", "task": "__MXU_GOTO__", "task_id": g2["id"]},
                ]})
                self.assertEqual(bres["applied_count"], 2)
                saved2 = json.loads(cfg_p.read_text(encoding="utf-8"))
                self.assertEqual(saved2["instances"][0]["loopSettings"], {"enabled": True, "count": 5, "intervalSecs": 20, "stopOnError": False})
                goto_left = [it for it in saved2["instances"][0]["tasks"] if it["taskName"] == "__MXU_GOTO__"]
                self.assertEqual(len(goto_left), 1)
                self.assertEqual(goto_left[0]["id"], g1["id"])

            # 3. 在线控制桥热路由：set_page_loop PUT / 自动继承 loopSettings / 显式 disabled 覆盖 / start_from / Goto 透传
            srv, port, state = self._start_mock_bridge(token, json.loads(cfg_p.read_text(encoding="utf-8")))
            try:
                (troot / "config" / ".mcp-control.json").write_text(json.dumps({
                    "version": 1, "pid": 9999, "host": "127.0.0.1", "port": port, "token": token,
                }), encoding="utf-8")
                with mock.patch.object(self.mcp, "ROOT", troot), \
                     mock.patch.object(self.mcp, "CONFIG", cfg_p), \
                     mock.patch.object(self.mcp, "BACKUPS", bak_p), \
                     mock.patch.object(self.mcp, "load_interface", return_value=iface), \
                     mock.patch.object(self.mcp, "running", return_value=True):
                    olp = self.mcp.set_page_loop({"page": "主力", "enabled": True, "count": 2, "interval_secs": 10, "stop_on_error": False})
                    self.assertEqual(olp["applied_via"], "gui_bridge")
                    # 在线 get_task_options 优先读取控制桥内存态配置（非旧磁盘）
                    self.mcp.set_task_option({"page": "主力", "task": "__MXU_GOTO__", "task_id": g1["id"], "option": "max_jumps", "value": 6})
                    live_opts = self.mcp.get_task_options({"task": "__MXU_GOTO__", "page": "主力", "task_id": g1["id"]})
                    self.assertEqual(live_opts["current"]["max_jumps"], 6)
                    self.mcp.set_task_option({"page": "主力", "task": "__MXU_GOTO__", "task_id": g1["id"], "option": "max_jumps", "value": 4})

                    # restart_task 省略 items：自动带入 checked __MXU_GOTO__（保留 id）与已保存 loopSettings
                    self.mcp.tool_restart_task({"start_from": t2})
                    rbody = [r for r in state["requests"] if r["path"] == "/mcp/v1/tasks/restart"][-1]["body"]
                    self.assertEqual([t["name"] for t in rbody["tasks"]], [t1, t2, "__MXU_GOTO__"])
                    self.assertEqual(rbody["tasks"][2]["entry"], "__MXU_FLOW_GOTO__")
                    self.assertEqual(rbody["tasks"][2]["id"], g1["id"])
                    self.assertEqual(rbody["tasks"][2]["pipeline_override"]["max_jumps"], 4)
                    self.assertEqual(rbody["loop_config"], {"enabled": True, "count": 2, "interval_secs": 10, "stop_on_error": False})
                    self.assertEqual(rbody["start_from_index"], 1)

                    # start_task_queue：内联 {"type":"goto"} + 显式 loop_config.enabled=False 覆盖已保存 loopSettings
                    self.mcp.tool_start_task_queue({
                        "page": "主力",
                        "items": [t1, t2, {"type": "goto", "target_step": 1, "max_jumps": 1, "wait_seconds": 0.5}],
                        "loop_config": {"enabled": False},
                        "start_from": 2,
                    })
                    sbody = [r for r in state["requests"] if r["path"] == "/mcp/v1/tasks/start"][-1]["body"]
                    self.assertEqual(sbody["start_from_index"], 1)
                    self.assertEqual(sbody["loop_config"]["enabled"], False)
                    self.assertEqual(sbody["tasks"][2]["entry"], "__MXU_FLOW_GOTO__")
                    self.assertEqual(sbody["tasks"][2]["pipeline_override"], {
                        "target_step": 1, "target_task_id": "", "max_jumps": 1, "wait_seconds": 0.5,
                    })
            finally:
                srv.shutdown()
                srv.server_close()

    def test_offline_task_runner_pc_goto_loop_and_antispin(self):
        import tempfile, time

        gb = _load_module("game_bridge", ROOT / "ai" / "game_bridge.py")
        _load_module("override_builder", ROOT / "ai" / "override_builder.py")
        tr = _load_module("task_runner", ROOT / "ai" / "task_runner.py")
        iface = {
            "version": "0.1.8", "global_options": [], "options": {},
            "tasks": [
                {"name": "t_a", "entry": "Entry_A", "group": ["daily"], "option": []},
                {"name": "t_b", "entry": "Entry_B", "group": ["daily"], "option": []},
            ],
        }

        def _make_fake_session(executed):
            class _Job:
                def __init__(self, entry):
                    self.done = True
                    self.succeeded = True
                    executed.append(entry)
                def wait(self):
                    return self
            class _Tasker:
                def post_task(self, entry, _ov):
                    return _Job(entry)
                def post_stop(self):
                    return None
                def clear_custom_action(self):
                    pass
                def remove_sink(self, _h):
                    pass
            return (object(), _Tasker(), {})

        def _wait_done(runner, root):
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                st = runner.get_status(root, log_limit=0)
                if st["state"] not in ("running", "stopping"):
                    return st
                time.sleep(0.02)
            self.fail("runner did not finish in time")

        with tempfile.TemporaryDirectory() as td:
            troot = Path(td)
            # 1. target_task_id 优先 + max_jumps=1 + 外层 loop_count=2
            executed = []
            runner = tr.ManagedTaskRunner()
            with mock.patch.object(runner, "_create_session", side_effect=lambda *_: _make_fake_session(executed)):
                res = runner.start_task_queue(
                    troot, iface, None,
                    {
                        "items": [
                            {"id": "id_a", "task": "t_a"},
                            {"id": "id_b", "task": "t_b"},
                            {"type": "goto", "target_step": 1, "target_task_id": "id_b", "max_jumps": 1, "wait_seconds": 0},
                        ],
                        "loop_count": 2,
                        "loop_interval_seconds": 0,
                    },
                    maapetit_running=False,
                    connect_fn=lambda _r: (object(), {"foreground": True}),
                    require_fg_fn=lambda _i: None,
                )
                self.assertEqual(res["max_loops"], 2)
                st = _wait_done(runner, troot)
            self.assertEqual(st["state"], "succeeded")
            self.assertEqual(executed, ["Entry_A", "Entry_B", "Entry_B", "Entry_A", "Entry_B", "Entry_B"])

            # 2. 自跳拒绝 -> failed
            executed2 = []
            runner2 = tr.ManagedTaskRunner()
            with mock.patch.object(runner2, "_create_session", side_effect=lambda *_: _make_fake_session(executed2)):
                runner2.start_task_queue(
                    troot, iface, None,
                    {"items": [{"task": "t_a"}, {"type": "goto", "target_step": 2, "max_jumps": 1, "wait_seconds": 0}]},
                    maapetit_running=False,
                    connect_fn=lambda _r: (object(), {"foreground": True}),
                    require_fg_fn=lambda _i: None,
                )
                st2 = _wait_done(runner2, troot)
            self.assertEqual(st2["state"], "failed")

            # 3. 两个虚拟 Goto 互跳：连续 8 次纯虚拟跳转触发防空转中止
            executed3 = []
            runner3 = tr.ManagedTaskRunner()
            with mock.patch.object(runner3, "_create_session", side_effect=lambda *_: _make_fake_session(executed3)):
                runner3.start_task_queue(
                    troot, iface, None,
                    {"items": [
                        {"type": "goto", "target_step": 2, "max_jumps": 0, "wait_seconds": 0},
                        {"type": "goto", "target_step": 1, "max_jumps": 0, "wait_seconds": 0},
                    ]},
                    maapetit_running=False,
                    connect_fn=lambda _r: (object(), {"foreground": True}),
                    require_fg_fn=lambda _i: None,
                )
                st3 = _wait_done(runner3, troot)
            self.assertEqual(st3["state"], "failed")
            self.assertEqual(executed3, [])


if __name__ == "__main__":
    unittest.main()
