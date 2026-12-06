# 统一寻路模块架构设计草稿（`feature/future`）

> **状态**：设计草案（仅文档，**不改动**当前已部署运行的 5 阶段海钓代码）  
> **适用分支**：`HuanXinPR/MaaPetit` fork 的 `feature/future`（基线提交 `94f3ab2`）  
> **边界声明**：本草案不混入上游 PR `#33`（`pr/npc-chat`）与 `#36`（`pr/fishing-improvements`），也不在源仓库 `architect9331/MaaPetit` 公开创建 Issue。

---

## 1. 背景与核心思路

当前 `feature/future` 已落地两套成熟但分散的寻路链路：

- **信标追踪链路**（`agent/navigation/beacon_nav.py` + `map_river_nav.py`）：打开 `M` 地图点选友邻/设施追踪，再沿大世界菱形信标奔跑接近（服务找友邻聊天、星空街市、河钓起锚）。
- **海岸线闭环巡逻链路**（`agent/coastal_patrol.py` + `agent/coastal_vision.py` + `agent/navigation/map_player_loc.py`）：最俯视视角下沿深海分界线巡线，配合 `SouthCoastPanoramaCache`（`north_up_pano_px` 2D 坐标底座 + 边缘离屏方向标签 `◀` 检测）、`CoastDeadReckoner`（关键时刻开图校准）、木栈桥 2 阶原地升级绕行与近尽头巨石提前掉头。

随着后续多任务扩展（赶海 `#6`、找 NPC `#32`、格连商店 `#34`、种菜/浇花/砍树/采矿 `#35` 等），采用「**模块化统一寻路底座 + 可插拔轻量策略**」，并坚持**三层解耦原则**：

- **感知层（可插拔，适合逐步替换 ONNX）**：负责识别水面、可行走沙滩/陆地、木栈桥、遮阳伞、尽头巨石、NPC 与地图箭头；**ONNX 只当“眼睛”，不当“手脚”**。
- **定位与规划层（确定性经典算法）**：`M` 地图全景缓存匹配 + 俯视主画面 2D 视觉里程计（ORB / 帧差）+ 航位推算，按需从 1D 拓扑坐标 `t ∈ [0, 1]` 演进至 2D 可行走栅格 + A\* 全局粗路点。
- **控制层（确定性经典控制）**：保持 Pure Pursuit 贴岸巡线、局部避障与兜底掉头状态机，不采用端到端模仿学习 ONNX，保证可排查与零失控。

---

## 2. 目录决策：直接复用 `agent/navigation/`

不新建平级顶层目录。`agent/` 现有扁平四包结构为 `action/`、`daily/`、`navigation/`、`recognition/`，且 `agent/navigation/__init__.py`（L1）原始定位即：

> `"""Screenshot-based navigation, independent of daily-task selection."""`

当走位策略达到 `>= 3` 个时，再在 `agent/navigation/` 下增加一层 `strategies/` 子目录：

```text
agent/navigation/
├── __init__.py          # 仅导出稳定的公共接口与数据类
├── models.py            # 公共异常、dataclass & Protocol 接口（零 OpenCV 重依赖）
├── controller.py        # 现有：底层 Win32 键鼠 / 镜头输入（ForegroundInput 等）
├── motion.py            # 安全按键上下文、SprintController、俯视角保持、自动跳跃
├── map_session.py       # 收口 3 处重复的 M 图安全开/关、防误点背包、OCR 复核、点追踪
├── map_panorama.py      # 泛化 SouthCoastPanoramaCache -> IslandPanoramaCache（局部带 & 全岛 2D 全景 + 边缘 ◀ 方向）
├── grid_planner.py      # 后续（Phase C）：全景 -> 2D 可行走栅格 -> A* 粗路点（星海岛自动降级纯视觉）
├── odometry.py          # 帧差 + 2D ORB 里程计 + 航位推算 + 统一卡死/乒乓判定
├── avoidance.py         # 通用局部避障（防涉水、绕障碍、绕栈桥升级重试）
├── terrain.py           # TerrainProvider 协议 + OpenCV 默认实现（后续挂轻量 ONNX 分割/检测）
├── map_player_loc.py    # 保留薄兼容层（委托给 map_session / map_panorama，避免炸单测）
├── map_river_nav.py     # 现有：河道锚点选择（改调 map_session）
├── beacon_nav.py        # 现有：信标追踪（改调 map_session / motion / odometry）
└── strategies/          # 策略 >= 3 个时启用
    ├── __init__.py
    ├── shoreline.py     # 贴岸巡逻（海钓 / 赶海 #6 / 海滩拾取共用）
    ├── beacon.py        # 追信标（找 NPC #32 / 去格连商店 #34 共用）
    ├── waypoint.py      # 2D A* 粗路点跟踪（跨区日常 / 砍树采矿 #35 V2）
    └── grid.py          # 蛇形网格步进（浇花 / 种菜 #35 V1）
```

**兼容保护**：重构初期 `agent/coastal_patrol.py` 与 `agent/navigation/map_player_loc.py` 均保留薄兼容 re-export 层，避免破坏现有 `292` 条单元测试中的 `mock.patch` 锚点。

---

## 3. 待收口的 4 处现有重复实现

以下位置均基于 `feature/future`（`94f3ab2`）源码核实：

| # | 重复能力 | 现有分散位置（`文件:行号`） | 收口目标模块 |
| :--- | :--- | :--- | :--- |
| 1 | **`M` 图安全开/关 + OCR 复核**（含先 `VK_M` 后 OCR 确认再点 `(1222,40)` 防误点 `E` 背包 `(1227,39)`） | `agent/navigation/beacon_nav.py:148` (`_is_map_open`) / `:164` (`open_map`)<br>`agent/navigation/map_river_nav.py:302` (`_close_map_with_verify`) / `:314` (`_click_track_and_close`)<br>`agent/navigation/map_player_loc.py:865` (`probe`) / `:1190` (`probe_key_moment`) | `agent/navigation/map_session.py` |
| 2 | **水域掩膜 / 防涉水判定** | `agent/navigation/beacon_nav.py:288` (`_ocean_mask`)<br>`agent/coastal_vision.py:299` (`segment_open_ocean`) / `:968` (`segment_fish_water_candidates`)<br>`agent/river_vision.py:620` (`segment_river_water`) | `agent/navigation/terrain.py`（注：继续严格分离「导航深海掩膜」与「鱼影检测宽松水掩膜」） |
| 3 | **帧差位移 / ORB 里程计 / 卡死判定** | `agent/navigation/beacon_nav.py:336` (`_scene_motion`)<br>`agent/coastal_patrol.py:315` (`update_progress_anchor`)<br>`agent/action/coastal_fishing.py:729` & `:2052`（内联 `stall_ticks`） | `agent/navigation/odometry.py` |
| 4 | **冲刺管理交叉依赖** | `agent/coastal_patrol.py:232` (`should_patrol_sprint`) / `:272` (`ensure_patrol_sprint`) 运行时反向导入 `agent/navigation/beacon_nav.py:273` (`_is_sprinting`) | `agent/navigation/motion.py` (`SprintController`) |

---

## 4. 核心共用接口（`agent/navigation/models.py`）

`models.py` 保持**零 OpenCV 重依赖**（`np.ndarray` 仅放 `TYPE_CHECKING` 或 `Any`），当前已有 `NavigationError` / `GameWindowClosed` / `NavigationStuckError`（L4–L13）。在此基础上新增 5 个 `Protocol` + 配套不可变/轻量 `dataclass`，以及上层单步策略协议：

```python
from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol


# --- 数据契约 ---

@dataclass(frozen=True)
class TerrainMask:
    """单帧地形感知结果（由 OpenCV 或轻量 ONNX 后端产出）。"""
    water: Any | None = None          # 严格导航水域掩膜（严禁混入浅青鱼区或冷夜草坪）
    walkable: Any | None = None       # 可行走干沙 / 草地 / 道路掩膜
    obstacle: Any | None = None       # 礁石 / 悬崖 / 树干 / 不可通行障碍掩膜
    pier_hit: bool = False            # 木栈桥 / 坡道 / 遮阳伞命中
    pier_score: float = 0.0
    boulder_wall: bool = False        # 正前方巨石横墙命中
    boulder_ratio: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MapPose:
    """统一地图位姿（兼容 1D 南岸 t、2D 全岛全景坐标、离屏方向与星海岛降级）。"""
    x: float | None = None            # north_up_pano_px X（或单帧归一化 X）
    y: float | None = None            # north_up_pano_px Y
    t: float | None = None            # 1D 海岸线归一化滩位 [0.0=西, 1.0=东]
    zone: str = ""                    # 例如 "south_coast" | "inland" | "star_sea"
    confidence: float = 0.0
    offscreen_dir: Literal["west", "east", "north", "south"] | None = None
    mode: str = ""                    # "name" | "arrow" | "translation" | "pano" | "null"


@dataclass(frozen=True)
class MotionState:
    """单步视觉里程计与卡死/乒乓诊断状态。"""
    dx: float = 0.0
    dy: float = 0.0
    speed: float = 0.0
    stalled: bool = False
    hard_stalled: bool = False
    advanced: bool = False
    ping_pong: bool = False


@dataclass(frozen=True)
class NavDecision:
    """策略单步输出（不直接吞掉 action 主 while 循环）。"""
    kind: Literal[
        "move",          # 常规前进 / 平移 / 转向
        "turn_around",   # 海岸尽头或死锁 180° 掉头
        "bypass",        # 触发局部绕障 / 绕木栈桥
        "probe_map",     # 关键时刻建议打开 M 地图校准
        "arrived",       # 抵达目标或完成一趟巡逻
        "pause",         # 临时停步等待（如原地转向/视角恢复）
        "abort",         # 不可恢复，交由 action 决定停机或回退
    ]
    fwd: float = 0.0                  # [-1, 1]
    strafe: float = 0.0               # [-1, 1]（左负右正）
    yaw_dx: int = 0
    pitch_dy: int = 0
    want_sprint: bool = False
    want_jump: bool = False
    reason: str = ""


# --- 5 个核心共用 Protocol ---

class MotionDriver(Protocol):
    """输入驱动抽象：可替换 PC ForegroundInput 或未来 ADB MaaTouch 虚拟摇杆。"""
    def move(self, fwd: float, strafe: float) -> None: ...
    def turn(self, dx: int, dy: int = 0) -> None: ...
    def jump(self) -> None: ...
    def set_sprint(self, want: bool, *, frame: Any | None = None, now: float = 0.0) -> None: ...
    def release_all(self) -> None: ...


class TerrainProvider(Protocol):
    """地形感知抽象：默认 OpenCVTerrainProvider，后续可切换 OnnxTerrainProvider。"""
    def analyze(self, frame: Any, *, near_coast_end: bool = False) -> TerrainMask: ...


class MapSession(Protocol):
    """M 地图会话抽象：with session.open(runtime): 进入，`try/finally` 必定安全退图。"""
    def open(self, runtime: Any) -> AbstractContextManager[Any]: ...
    def drag(self, dx: int, dy: int, *, duration_ms: int = 340, post_delay: float = 0.30) -> Any: ...
    def track_target(self, name: str, *, aliases: tuple[str, ...] = ()) -> bool: ...


class MapLocator(Protocol):
    """地图定位抽象：统一 1D 南岸、2D 全岛全景、边缘 ◀ 指示与星海岛 NullLocator。"""
    def locate(self, frame: Any, *, runtime: Any | None = None) -> MapPose: ...


class OdometryTracker(Protocol):
    """视觉里程计与卡死判定抽象。"""
    def step(self, frame: Any, dt: float, *, sprinting: bool = False) -> MotionState: ...
    def reset(self) -> None: ...


# --- 单步策略 Protocol ---

class NavStrategy(Protocol):
    """上层走位策略统一由 action 主循环逐帧驱动，不独占 while 循环。"""
    def step(self, frame: Any, now: float) -> NavDecision: ...
    def reset(self) -> None: ...
```

---

## 5. 架构红线与单向依赖

### 两条核心架构红线

1. **业务绝不进 `navigation/`**：抛竿、收线、咬钩/红线检测、吃食物、对话选项、烹饪、浇水、拾取过滤全部留在 `agent/action/` 与各任务视觉模块；`action` 主循环每帧**先判业务目标**（例如鱼影、对话气泡、低体力、友邻来电），无业务动作时才调用 `strategy.step(frame, now)`。
2. **严格单向依赖**：彻底消除 `coastal_patrol` ↔ `beacon_nav` 这类横向/反向导入：

```mermaid
flowchart TD
    A["agent/action/*<br/>(业务逻辑主循环：海钓 / 河钓 / 赶海 / 友邻聊天 / 农耕)"]
    S["agent/navigation/strategies/*<br/>(shoreline / beacon / waypoint / grid)"]
    B["agent/navigation 基础服务<br/>(motion / map_session / map_panorama / grid_planner / odometry / avoidance / terrain)"]
    C["agent/navigation/controller.py<br/>(底层键鼠与镜头输入)"]
    M["agent/navigation/models.py<br/>(异常 / dataclass / Protocol，零 OpenCV 依赖)"]

    A --> S
    A --> B
    S --> B
    B --> C
    S --> M
    B --> M
    C --> M
```

### 既有工程硬红线（演进中不可违背）

- **MaaFramework 单线程 IPC**：`capture_frame()` / `post_screencap()` 必须在主线程同步调用，严禁放入 `ThreadPoolExecutor` 或后台线程（避免 `Transceiver.cpp:515 size mismatch`）。
- **导航掩膜与鱼区掩膜分离**：`TerrainMask.water` 必须对应严格 `segment_open_ocean`（`agent/coastal_vision.py:299`），绝不混入浅青鱼区或冷夜青绿草坪（`segment_fish_water_candidates` 仅限钓鱼业务检索使用）。
- **`M` 地图安全退图**：`MapSession` 退出时必须先按 `VK_M`，仅当 OCR 复核确认仍在地图界面才点击关闭钮 `(1222, 40)`，防止误点右上角 `E` 背包 `(1227, 39)`。
- **固定默认中心适配**：`M` 地图打开时不以玩家为中心，需延续「1 次性拖扫拼接缓存 + 单帧匹配 + 优先读取边缘离屏 `◀`/`▶` 方向 + 最多 1 次定向拖拽 + 仅关键时刻开图」策略。
- **零遥测与本地优先**：`feature/future` 严禁引入遥测上报或远端样本上传；全景缓存（`cache/`）与难例帧（`debug/fish_dataset/`，2 GiB 滚动 LRU）均为 100% 本地文件。

---

## 6. 分批演进计划（Phase A–D）

每批保持小步可回滚，独立通过全量 `unittest` 与离线回归矩阵后才进入下一批：

| 阶段 | 目标与改动范围 | 对接任务 / Issue | 退出标准 |
| :--- | :--- | :--- | :--- |
| **Phase A**<br>纯等价去重 | 抽出 `map_session.py`、`motion.py`（`SprintController` + 俯角保持 + 跳跃节流）、`odometry.py`；将 `beacon_nav.py`、`map_river_nav.py`、`map_player_loc.py`、`coastal_patrol.py` 改为委托调用，保留薄兼容 re-export。 | 全部寻路任务减债 | **零行为变更**；全量 `292+` 单测与 `25/25` 离线矩阵全绿，不删改既有 `mock.patch` 断言。 |
| **Phase B**<br>通用全景引擎 | 将 `SouthCoastPanoramaCache`（`map_player_loc.py:1429`，已预留 `coord_frame="north_up_pano_px"`、`origin_px`、`walkable_bounds`、`landmarks`、`traversable_grid_path`）拆分为通用拖拼匹配引擎 `IslandPanoramaCache` + 南岸配置，扩展支持多行 2D 全岛全景与 `MapPose` 统一输出；星海航行岛自动切换 `NullLocator`。 | `#6` 赶海、`#32` 友邻、`#34` 商店、海钓 | 合成 + 实拍瓦片拼接/持久化/单帧匹配单测全绿；`south_coast_pano.{png,json}` 格式平滑兼容。 |
| **Phase C**<br>2D A\* 路点与策略层 | 新增 `grid_planner.py`（全景 → 2D 可行走栅格 → A\* 粗路点 + 路径抽稀）与 `strategies/`（`shoreline`、`beacon`、`waypoint`、`grid`），两次开 `M` 图之间由俯视主画面 2D 视觉里程计衔接，贴水段继续交给 `shoreline`。 | `#35` 种菜/浇花 V1（`grid`）与砍树/采矿 V2（`waypoint`）、`#6` 赶海折返做菜、`#34` 去格连商店、`#40` 跨区串联 | 离线合成岛屿障碍图 A\* 寻路/重规划单测通过；星海岛无地图自动降级不报错。 |
| **Phase D**<br>感知层 ONNX 升级 | 在 `terrain.py` 后接入 `OnnxTerrainProvider`：轻量目标检测（栈桥/遮阳伞/尽头巨石/NPC/贝壳/地图箭头）与 4 类低分辨率语义分割（`256×144` / `320×180`：可走地、水、栈桥、障碍，同步服务 `grid_planner` 切分可行走栅格）。 | 全时段/黄昏/冷夜/跨季节鲁棒性 | 保持 `TerrainProvider` 契约不变，无模型时自动回退 `OpenCVTerrainProvider`；CPU 单帧延迟满足巡逻预算。 |

### Phase D 数据与训练环境备忘

- **本地数据来源**：`agent/hard_frame_collector.py` 已在运行期自动采集 `nofish30` / `verify_fail` / `hit_cast` 难例帧（`E:\MaaPetit\debug\fish_dataset\`，2 GiB 滚动上限）；可用现有 `fish_n_640.onnx` 预打框、SAM2-tiny/small 辅助分割标注。
- **本机算力与环境隔离**：本机配备 Ryzen 9 7940HX + 32 GB RAM + RTX 4060 Laptop GPU 8 GB（训练时建议关闭游戏释放显存）。PyTorch CUDA / Ultralytics 必须安装在**独立 Python venv**，严禁污染 `E:\MaaPetit\python\` 嵌入式运行环境；仅将导出的 `.onnx` 放入 `resource/model/`。
- **上游参考备选（`mywen35-beep/XXB`，GPL-3.0）**：仓库 `assets/local/` 含两个现成模型 `baixian_n_960.onnx`（5.99 MiB，白线巡逻）与 `haiyang_n_960.onnx`（10.76 MiB，海洋/海岸线），无公开 `.pt` 权重与训练脚本。后续若评估引入，须先核实许可证兼容、`THIRD_PARTY_NOTICES.md` 归属、黄昏/冷夜实测效果及 `960` 输入 CPU 耗时（约 `640` 的 `2.25×`）。

---

## 7. 待拍板的开放问题

1. **启动时机**：是否先完成本轮 `feature/future`（`94f3ab2`）2 小时真机海钓实测验收，再开启 **Phase A** 等价去重？
2. **`grid_planner` 栅格分辨率**：全岛 2D 全景 `scale=0.5` 下，A\* 栅格默认步长选 `8 px` 还是 `12 px`（影响路径平滑度与膨胀安全边距）？
3. **跨平台 `MotionDriver`**：Phase A 是否先只落地 PC `ForegroundInput` 适配器，待实际需要移动端 ADB 时再补 `MaaTouch` 虚拟摇杆实现？
4. **鱼影 ONNX 协同策略**：`feature/future` 后续是否将 `fish_n_640.onnx` 从当前的 `OpenCV ∪ ONNX` 并集调整为「ONNX 主导 + 金边鱼/严格深海边缘 CV 补盲」，以同步压低误报与单帧延迟（`~184 ms -> ~90–100 ms`）？
