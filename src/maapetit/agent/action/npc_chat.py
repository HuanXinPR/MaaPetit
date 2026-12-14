"""Automatic cyclic chat with a specified resident in 《星布谷地》(Petit Planet).

Pure vision / OCR state machine reusing existing repository primitives:
- `daily.catalog.resident_name_candidates` for bidirectional OCR variant lookup.
- `navigation.beacon_nav.start_map_tracking` & `BeaconNavigator` for overworld beacon nav
  (skipped whenever dialogue is already open or `[F] <target>` is visible nearby).
- `daily.exploration.DialogueDetector` for cream dialogue bubble, choice pills,
  3-dot waiting wave (`○ ○ ○`), teardrop, and typing detection.
- `daily.runtime.Runtime` for key bindings (`interact` / `skip`, including `MouseLeft`),
  OCR, box clicking, and cooperative stop handling.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
import time as wall_time
from typing import Any, Callable, Literal, Sequence

from maa.custom_action import CustomAction

from maapetit.agent.client_config import parse_custom_param
from maapetit.agent.daily.catalog import RESIDENT_NAME_ALIASES, STAR_EXPRESS_NPCS, resident_name_candidates
from maapetit.agent.navigation.models import GameWindowClosed, NavigationError
from maapetit.agent.registration import agent_action
from maapetit.agent.task_control import TaskStopped


# 覆盖 `daily/exploration.py:40` 与 `beacon_nav.py:50` 下边界（y=60..520）的 1280×720 右侧选项列 ROI。
CHOICE_ROI = (800, 60, 440, 460)
# 对话气泡左上肩部说话人名牌胶囊 ROI（y=488..540 位于气泡正文 y=535 上沿之上，与 CHOICE_ROI 无重叠）。
DIALOGUE_SPEAKER_ROI = (330, 488, 250, 52)
# 大世界 `[F] 友邻` 交互胶囊在 1280×720 下的经验位置（仅作 `interact_f.png` 模板漏检时的兜底）。
INTERACT_PILL_X_MIN, INTERACT_PILL_X_MAX = 840, 930
INTERACT_PILL_Y_MIN, INTERACT_PILL_Y_MAX = 330, 530
# 友邻自由文本输入弹窗（「请输入」居中暖米白椭圆 + 底部「取消」/「确认」深色胶囊，1280×720 实机标定）。
TEXT_INPUT_MODAL_ROI = (410, 220, 460, 210)
TEXT_INPUT_HEADER_ROI = (530, 145, 220, 95)
TEXT_INPUT_BUTTONS_ROI = (380, 450, 520, 85)
TEXT_INPUT_MODAL_CREAM_RATIO = 0.55
MAX_MODAL_CANCEL_RETRIES = 3
MAX_EXIT_CLICK_ATTEMPTS = 4
MAX_CONSECUTIVE_SAME_EXIT_CLICKS = 3
EXIT_WAIT_HARD_TIMEOUT_S = 10.0
MAX_EMPTY_PILL_OCR_RETRIES = 3

_CJK_SPEAKER_RE = re.compile(r"^[\u4e00-\u9fff]{2,5}$")
_SPEAKER_SENTENCE_PUNCT = frozenset("。！？!?，,、；;…")
_NON_SPEAKER_LABELS = frozenset({
    "请输入", "取消", "确认", "确定", "跳过", "继续", "对话", "提示", "自动", "历史", "关闭", "返回",
})
_KNOWN_RESIDENT_NAMES: tuple[str, ...] = tuple(dict.fromkeys((
    *STAR_EXPRESS_NPCS,
    "幻雪", "巴彦", "艾莎莎尼", "莫白", "格连", "墨尔斯", "西薇", "阿莱", "谷多曼",
    *RESIDENT_NAME_ALIASES.keys(),
    *(alias for aliases in RESIDENT_NAME_ALIASES.values() for alias in aliases),
)))

# 一级对话菜单中继入口（公测文案会随机轮换，如「找你有点事。」「有点事找你。」，不计作完成轮次）。
SUBMENU_CHOICE_KEYWORDS: tuple[str, ...] = (
    "找你有点事", "有点事找你", "有事找你", "找你有事", "有事想找你", "有点事",
)
# 二级聊天入口（公测文案会随机轮换，如「找你聊天。」「聊点什么吗？」「闲聊一下。」「和你聊聊。」「我们聊天吧？」）。
CHAT_CHOICE_KEYWORDS: tuple[str, ...] = (
    "找你聊天", "我们聊天吧", "聊天吧", "和你聊聊", "聊一聊", "闲聊", "聊点什么", "聊聊吗", "聊聊天",
    "随便聊聊", "再聊聊", "陪你聊聊", "一起聊聊", "聊会儿", "聊两句", "说说话", "唠唠",
)
EXIT_CHOICE_KEYWORDS: tuple[str, ...] = (
    "现在没事了", "没事了", "没什么事", "晚点再聊", "待会再聊", "一会儿再聊",
    "下次再聊", "下次聊", "下次再说", "改天再聊", "回头再聊", "有空再聊",
    "我想好再找你", "想好再找你", "想好了再",
    "先不聊了", "不打扰了", "再见", "先走了", "回见", "离开", "取消",
)
SKIP_CHOICE_KEYWORDS: tuple[str, ...] = (
    "送礼", "赠礼", "赠送", "去星空街市", "传送", "购买", "商店", "充值", "兑换",
    "委托", "帮忙", "拍照", "合影", "邀约", "装扮", "搬家", "管理", "浇水",
)
# 触发「请输入」自由文本弹窗的回复选项关键词（PaddleOCR 常丢弃末尾「……」，需同时匹配无省略号前缀）。
INPUT_TRIGGER_REPLY_KEYWORDS: tuple[str, ...] = (
    # 家族 A：首次询问个人偏好（通常为第 1 项，实机已确认书籍/动画/电影均为「最近看过……」）。
    "最近看过", "最近听过", "最近玩过", "最近吃过", "最近喝过", "最近读过",
    "最近追过", "最近去过", "最近逛过", "最近买过", "最近做过", "最近学过",
    "最近爱上", "最近迷上", "最近在看", "最近在听", "最近在玩", "最近在读",
    "最近在追", "最近在学", "我想输入", "自己写",
    # 家族 B：复核已有记忆时的改写入口（通常为第 2 项，实机已确认「最近有听其他歌曲。」「我喜欢喝其他饮料。」）。
    "其他歌曲", "其他音乐", "其他饮料", "其他饮品", "其他食物", "其他美食",
    "其他甜品", "其他水果", "其他电影", "其他书籍", "其他书", "其他动画",
    "其他动漫", "其他番", "其他剧", "其他游戏", "其他运动", "其他爱好",
    "其他颜色", "其他动物", "其他宠物", "其他地方",
    "有听其他", "有看其他", "有玩其他", "有吃其他", "有喝其他",
    "喜欢喝其他", "喜欢吃其他", "喜欢看其他", "喜欢听其他", "喜欢玩其他",
    "最近换了", "换一个", "改一下",
)
# 家族 A 安全跳过「请输入」的否定/暂缓回复关键词（实机已确认「最近没看书/动画/电影。」）。
SAFE_NO_INPUT_REPLY_KEYWORDS: tuple[str, ...] = (
    "没看", "没听", "没玩", "没吃", "没喝", "没读", "没追", "没去", "没逛", "没买", "没做", "没学",
    "暂时没有", "没有什么", "没有特别", "没有喜欢", "没什么", "还没",
    "想不起", "记不清", "记不得", "说不上", "不太清楚", "不知道",
    "不怎么", "不太看", "不太听", "不太玩", "不太吃", "不太喝", "不太喜欢",
    "平时不", "不爱看", "不爱听", "不爱吃", "不爱喝", "都不", "保密", "是秘密",
)
SAFE_NO_INPUT_REPLY_EXACT = frozenset({
    "没有", "没", "无", "还没有", "都没有", "都没看", "都没听", "都没玩", "不确定", "随便", "都行",
})
# 家族 B 复核已有记忆时的安全确认回复（实机已确认「对，我听了。」「对，我喜欢。」）。
MEMORY_CONFIRM_REPLY_KEYWORDS: tuple[str, ...] = (
    "对，我", "对,我", "对啊", "是的", "没错", "还是喜欢", "一直喜欢",
)
AVOID_REPLY_WINDOW_S = 12.0

VALID_NAV_MODES = frozenset({"auto", "nearby_only"})

DEFAULT_MAX_ROUNDS = 5
DEFAULT_NAV_TIMEOUT_S = 65.0
DEFAULT_ROUND_TIMEOUT_S = 90.0
DEFAULT_REACQUIRE_WAIT_S = 2.5

POLL_INTERVAL_S = 0.22
WAITING_DOTS_SLEEP_S = 0.25
CHOICE_CLICK_DELAY_S = 0.55
CHOICE_RECLICK_COOLDOWN_S = 1.6
SKIP_POST_DELAY_S = 0.42
INTERACT_POST_DELAY_S = 0.85
POST_INTERACT_WAIT_S = 3.2
POST_INTERACT_TRANSITION_WAIT_S = 6.5
INTERACT_RETRY_COOLDOWN_S = 1.2
EXIT_WAIT_TIMEOUT_S = 3.5

MAX_INTERACT_RETRIES = 3
MAX_CONSECUTIVE_NAV_FAILURES = 2
MAX_CONSECUTIVE_UNAVAILABLE = 2
DIALOGUE_EXIT_CONFIRM_FRAMES = 4

PILL_OCR_PAD_X = 6
PILL_OCR_PAD_Y = 4
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720


@dataclass(frozen=True)
class NpcChatConfig:
    target_name: str
    target_candidates: tuple[str, ...]
    max_rounds: int = DEFAULT_MAX_ROUNDS
    nav_mode: str = "auto"
    nav_timeout_s: float = DEFAULT_NAV_TIMEOUT_S
    round_timeout_s: float = DEFAULT_ROUND_TIMEOUT_S
    reacquire_wait_s: float = DEFAULT_REACQUIRE_WAIT_S


@dataclass(frozen=True)
class ChoiceItem:
    text: str
    box: tuple[int, int, int, int]
    is_pill: bool = True


ChoiceAction = Literal[
    "enter_submenu", "complete_and_enter_submenu",
    "click_chat", "complete_and_click_chat", "complete_and_exit",
    "click_reply", "exit_unavailable", "wait", "none",
]


@dataclass(frozen=True)
class ChoiceDecision:
    action: ChoiceAction
    choice: ChoiceItem | None = None
    reason: str = ""


@dataclass(frozen=True)
class NpcChatResult:
    succeeded: bool
    target_name: str
    completed_rounds: int
    exit_reason: str
    nav_attempts: int = 0


def _compact_text(text: str) -> str:
    return "".join(str(text or "").split())


def _matches_any(text: str, keywords: Sequence[str]) -> bool:
    compact = _compact_text(text)
    if not compact:
        return False
    return any(kw in compact for kw in keywords)


def _is_exit_text(text: str) -> bool:
    return _matches_any(text, EXIT_CHOICE_KEYWORDS)


def _is_skip_text(text: str) -> bool:
    return _matches_any(text, SKIP_CHOICE_KEYWORDS)


def _is_chat_text(text: str) -> bool:
    return _matches_any(text, CHAT_CHOICE_KEYWORDS) and not _is_exit_text(text) and not _is_skip_text(text)


def _is_submenu_text(text: str) -> bool:
    return _matches_any(text, SUBMENU_CHOICE_KEYWORDS) and not _is_exit_text(text) and not _is_skip_text(text)


def _reply_key(text: str) -> str:
    """归一化回复文案用于去重/避坑记忆（兼容 PaddleOCR 偶发丢失末尾省略号或标点）。"""
    return _compact_text(text).rstrip("….,，。！？!?")


def _is_memory_confirm_reply(text: str) -> bool:
    return _matches_any(text, MEMORY_CONFIRM_REPLY_KEYWORDS)


def _is_input_trigger_reply(text: str) -> bool:
    compact = _compact_text(text)
    if not compact:
        return False
    if compact.endswith(("……", "…", "...")):
        return True
    return any(kw in compact for kw in INPUT_TRIGGER_REPLY_KEYWORDS)


def _is_decline_no_input_reply(text: str) -> bool:
    compact = _compact_text(text)
    if not compact:
        return False
    if _reply_key(compact) in SAFE_NO_INPUT_REPLY_EXACT:
        return True
    return any(kw in compact for kw in SAFE_NO_INPUT_REPLY_KEYWORDS)


def _choose_best_reply(
    reply_items: Sequence[ChoiceItem],
    *,
    avoided_replies: Sequence[str] = (),
) -> ChoiceItem | None:
    """在多个普通回复选项中优先避开会弹出「请输入」的选项（首次询问选第 2 项，复核记忆保第 1 项）。"""
    if not reply_items:
        return None
    if len(reply_items) == 1:
        return reply_items[0]

    avoided_keys = {_reply_key(t) for t in avoided_replies if _reply_key(t)}
    pool = [it for it in reply_items if _reply_key(it.text) not in avoided_keys] or list(reply_items)
    if len(pool) == 1:
        return pool[0]

    # 1. 排除已知会触发文本输入弹窗的选项（含「最近看过(……)」、末尾省略号及「其他歌曲/饮料…」改写项）。
    non_triggers = [it for it in pool if not _is_input_trigger_reply(it.text)]
    if len(non_triggers) == 1:
        return non_triggers[0]
    candidates = non_triggers or pool

    # 2. 复核已有记忆题（如「对，我听了。」vs「最近换了别的歌」）：保留首位安全确认项，不改选「其他/别的」。
    if _is_memory_confirm_reply(candidates[0].text):
        return candidates[0]

    # 3. 首次询问题即便 PaddleOCR 丢了第 1 项末尾「……」，若存在明确的否定/暂缓回复（如「最近没看电影。」「暂时没有。」）也优先选它。
    for it in candidates:
        if _is_decline_no_input_reply(it.text):
            return it

    return candidates[0]


def _parse_non_negative_int(value, *, default: int, label: str) -> int:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        raise ValueError(f"{label}必须是非负整数（0 表示持续循环）。")
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(f"{label}必须是非负整数（0 表示持续循环）。")
        parsed = int(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return default
        try:
            parsed = int(text)
        except ValueError as err:
            raise ValueError(f"{label}必须是非负整数（0 表示持续循环）。") from err
    else:
        raise ValueError(f"{label}必须是非负整数（0 表示持续循环）。")
    if parsed < 0:
        raise ValueError(f"{label}不能为负数（0 表示持续循环）。")
    return parsed


def _parse_timeout(value, *, default: float, label: str, allow_zero: bool = False) -> float:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        raise ValueError(f"{label}必须是有效数字。")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as err:
        raise ValueError(f"{label}必须是有效数字。") from err
    if not math.isfinite(parsed) or (parsed < 0.0 if allow_zero else parsed <= 0.0):
        bound = "非负数" if allow_zero else "正数"
        raise ValueError(f"{label}必须是{bound}。")
    return parsed


def parse_npc_chat_params(raw) -> NpcChatConfig:
    """解析并校验 `maapetit.npc_chat` 的 `custom_action_param`。"""
    params = parse_custom_param(raw, "自动找友邻聊天参数")
    target_mode = str(params.get("target_mode") or "").strip()
    custom_name = str(params.get("custom_name") or "").strip()
    legacy_npc_name = str(params.get("npc_name") or "").strip()

    if target_mode.lower() == "custom":
        target_name = custom_name or legacy_npc_name
        if not target_name:
            raise ValueError("已选择自定义友邻模式，请在「自定义友邻名称」中填写友邻名字。")
    elif target_mode:
        target_name = target_mode
    else:
        target_name = legacy_npc_name or custom_name
        if not target_name:
            raise ValueError("未指定目标友邻名称，请选择预设友邻或填写自定义友邻名称。")

    nav_mode = str(params.get("nav_mode") or "auto").strip().lower()
    if nav_mode not in VALID_NAV_MODES:
        raise ValueError(f"不支持的定位模式「{nav_mode}」，仅支持 auto 或 nearby_only。")

    max_rounds = _parse_non_negative_int(params.get("max_rounds"), default=DEFAULT_MAX_ROUNDS, label="聊天轮数")
    nav_timeout_s = _parse_timeout(params.get("nav_timeout_s"), default=DEFAULT_NAV_TIMEOUT_S, label="寻路超时")
    round_timeout_s = _parse_timeout(params.get("round_timeout_s"), default=DEFAULT_ROUND_TIMEOUT_S, label="单轮对话超时")
    reacquire_wait_s = _parse_timeout(
        params.get("reacquire_wait_s"), default=DEFAULT_REACQUIRE_WAIT_S, label="交互提示等待时长", allow_zero=True,
    )
    return NpcChatConfig(
        target_name=target_name, target_candidates=resident_name_candidates(target_name),
        max_rounds=max_rounds, nav_mode=nav_mode,
        nav_timeout_s=nav_timeout_s, round_timeout_s=round_timeout_s, reacquire_wait_s=reacquire_wait_s,
    )


def select_dialogue_choice(
    choices: Sequence[ChoiceItem],
    *,
    chat_option_clicked: bool,
    progressed_after_choice: bool,
    need_more_rounds: bool,
    submenu_clicked: bool = False,
    submenu_entered: bool = False,
    ignored_names: Sequence[str] = (),
    avoided_replies: Sequence[str] = (),
) -> ChoiceDecision:
    """按 OCR 文本严格决策右侧对话选项（支持一级「找你有点事」→ 二级「找你聊天」），绝不盲点金色或首位胶囊。"""
    chat_item: ChoiceItem | None = None
    submenu_item: ChoiceItem | None = None
    exit_item: ChoiceItem | None = None
    reply_items: list[ChoiceItem] = []
    has_skip = False
    ignored_compact = tuple(_compact_text(n) for n in ignored_names if _compact_text(n))

    for item in choices:
        compact = _compact_text(item.text)
        if not compact:
            continue
        # 过滤气泡淡出与大世界 `[F] <友邻名>` 淡入重叠帧中混入的友邻名胶囊，防止误点。
        if ignored_compact and compact in ignored_compact:
            continue
        if _is_chat_text(compact):
            chat_item = chat_item or item
        elif _is_submenu_text(compact):
            submenu_item = submenu_item or item
        elif _is_exit_text(compact):
            exit_item = exit_item or item
        elif _is_skip_text(compact):
            has_skip = True
        elif item.is_pill:
            reply_items.append(item)

    # 兜底：若已点过一级入口进入二级菜单（即使中间按 skip 过了过场句）且出现未知随机聊天变体
    # （含「聊/谈/说」且与退出项并列、不含跳过词），视为聊天入口。
    if (
        chat_item is None
        and (submenu_clicked or submenu_entered)
        and not chat_option_clicked
        and submenu_item is None
        and exit_item is not None
        and reply_items
    ):
        chat_fallback = next(
            (it for it in reply_items if any(ch in _compact_text(it.text) for ch in ("聊", "谈", "说"))),
            None,
        )
        if chat_fallback is not None:
            chat_item = chat_fallback
            reply_items.remove(chat_fallback)

    reply_item = _choose_best_reply(reply_items, avoided_replies=avoided_replies)

    if chat_option_clicked:
        if not progressed_after_choice:
            # 刚点完聊天入口后菜单尚未收起时，不得误判为新一轮完成，防止计数虚增。
            if chat_item is not None:
                return ChoiceDecision("wait", chat_item, "聊天入口菜单尚未收起，等待进入对白")
            if reply_item is not None:
                return ChoiceDecision("click_reply", reply_item, "点击聊天回复选项")
            if submenu_item is not None or exit_item is not None or has_skip:
                return ChoiceDecision("wait", None, "等待聊天入口生效")
            return ChoiceDecision("none", None, "未发现安全可点击选项")

        # 已推进过至少一次对白/回复：若二级「找你聊天」重现，说明上一轮结束并停留在二级菜单。
        if chat_item is not None:
            if need_more_rounds:
                return ChoiceDecision("complete_and_click_chat", chat_item, "本轮完成并回到二级菜单，继续下一轮聊天")
            return ChoiceDecision("complete_and_exit", exit_item, "已达到目标轮数，退出二级菜单")

        # 若一级「找你有点事」重现，说明上一轮结束并退回一级菜单。
        if submenu_item is not None:
            if need_more_rounds:
                return ChoiceDecision("complete_and_enter_submenu", submenu_item, "本轮完成并回到一级菜单，重新进入子菜单")
            return ChoiceDecision("complete_and_exit", exit_item, "已达到目标轮数，退出一级菜单")

        if exit_item is not None and has_skip:
            return ChoiceDecision("complete_and_exit", exit_item, "本轮完成，菜单已无聊天入口")
        if reply_item is not None:
            return ChoiceDecision("click_reply", reply_item, "点击聊天回复选项")
        if exit_item is not None:
            return ChoiceDecision("complete_and_exit", exit_item, "本轮完成，点击退出选项")
        return ChoiceDecision("none", None, "仅有跳过类功能选项，避免误点")

    if chat_item is not None:
        return ChoiceDecision("click_chat", chat_item, "点击聊天入口选项")
    if submenu_item is not None:
        if submenu_clicked:
            return ChoiceDecision("wait", submenu_item, "一级菜单尚未切换至子菜单，等待展开")
        return ChoiceDecision("enter_submenu", submenu_item, "点击一级入口进入子菜单")
    if exit_item is not None:
        return ChoiceDecision("exit_unavailable", exit_item, "对话菜单无聊天入口，点击退出")
    if has_skip:
        return ChoiceDecision("exit_unavailable", None, "对话菜单仅有功能选项，无聊天入口")
    if reply_item is not None:
        return ChoiceDecision("click_reply", reply_item, "点击开场普通回复推进对话")
    return ChoiceDecision("none", None, "未识别到可用聊天选项")


def _box_center(box: Sequence[int]) -> tuple[int, int]:
    return (int(box[0]) + int(box[2]) // 2, int(box[1]) + int(box[3]) // 2)


def _point_in_box(px: int, py: int, box: tuple[int, int, int, int], pad: int = 4) -> bool:
    x, y, w, h = box
    return (x - pad) <= px <= (x + w + pad) and (y - pad) <= py <= (y + h + pad)


def _normalize_box(box: Sequence[int]) -> tuple[int, int, int, int]:
    return (int(box[0]), int(box[1]), int(box[2]), int(box[3]))


def _padded_roi(box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    px, py, pw, ph = box
    rx = max(0, px - PILL_OCR_PAD_X)
    ry = max(0, py - PILL_OCR_PAD_Y)
    rw = max(1, min(FRAME_WIDTH - rx, pw + 2 * PILL_OCR_PAD_X))
    rh = max(1, min(FRAME_HEIGHT - ry, ph + 2 * PILL_OCR_PAD_Y))
    return (rx, ry, rw, rh)


def collect_dialogue_choices(
    runtime,
    detector,
    frame,
    *,
    pills: Sequence[tuple[int, int, int, int]] | None = None,
    allow_roi_fallback: bool = True,
) -> list[ChoiceItem]:
    """收集右侧对话选项文本与点击框（逐胶囊 OCR + `CHOICE_ROI` 兜底合并去重）。"""
    raw_pills = detector._find_choice_pills(frame) if pills is None else pills
    pills_by_y = sorted((_normalize_box(b) for b in raw_pills), key=lambda b: (b[1], b[0]))

    items: list[ChoiceItem] = []
    matched_pills: set[int] = set()
    seen_keys: set[tuple[str, int]] = set()

    def _append_unique(text: str, box: tuple[int, int, int, int], *, is_pill: bool) -> None:
        cleaned = str(text or "").strip()
        compact = _compact_text(cleaned)
        if not compact:
            return
        cx, cy = _box_center(box)
        dedupe_key = (compact, cy // 18)
        if dedupe_key in seen_keys:
            return
        for existing in items:
            if _compact_text(existing.text) == compact and _point_in_box(cx, cy, existing.box, pad=12):
                return
        seen_keys.add(dedupe_key)
        items.append(ChoiceItem(text=cleaned, box=box, is_pill=is_pill))

    for idx, pill in enumerate(pills_by_y):
        hits = runtime.ocr(roi=_padded_roi(pill), frame=frame)
        ordered_hits = sorted(hits, key=lambda h: (int(h.box[1]), int(h.box[0])))
        combined = "".join(str(h.text).strip() for h in ordered_hits if str(h.text).strip())
        if combined:
            matched_pills.add(idx)
            _append_unique(combined, pill, is_pill=True)

    need_fallback = allow_roi_fallback and (
        not items
        or len(matched_pills) < len(pills_by_y)
        or not any(_is_chat_text(item.text) or _is_submenu_text(item.text) for item in items)
    )
    if need_fallback:
        roi_hits = runtime.ocr(roi=CHOICE_ROI, frame=frame)
        # 归并落在未识别胶囊框内的多行 OCR 文本。
        unmatched_buckets: dict[int, list[Any]] = {}
        loose_hits = []
        for hit in roi_hits:
            text = str(hit.text or "").strip()
            if not text:
                continue
            hbox = _normalize_box(hit.box)
            cx, cy = _box_center(hbox)
            owner = next(
                (i for i, pill in enumerate(pills_by_y) if _point_in_box(cx, cy, pill, pad=6)),
                None,
            )
            if owner is not None:
                if owner not in matched_pills:
                    unmatched_buckets.setdefault(owner, []).append(hit)
            else:
                loose_hits.append((text, hbox))

        for idx, bucket in unmatched_buckets.items():
            ordered = sorted(bucket, key=lambda h: (int(h.box[1]), int(h.box[0])))
            combined = "".join(str(h.text).strip() for h in ordered if str(h.text).strip())
            if combined:
                matched_pills.add(idx)
                _append_unique(combined, pills_by_y[idx], is_pill=True)

        # 未命中胶囊形状时仅采信聊天/一级入口/退出关键词，避免把背景 HUD 文字当成回复选项。
        for text, hbox in loose_hits:
            if _is_chat_text(text) or _is_submenu_text(text) or _is_exit_text(text):
                _append_unique(text, hbox, is_pill=False)

    items.sort(key=lambda item: (item.box[1], item.box[0]))
    return items


@dataclass(frozen=True)
class _FrameState:
    has_bubble: bool
    pills: tuple[tuple[int, int, int, int], ...]
    waiting_dots: bool
    hit: object | None
    choices: tuple[ChoiceItem, ...]

    @property
    def in_dialogue(self) -> bool:
        return bool(self.has_bubble or self.pills or self.waiting_dots or self.hit is not None or self.choices)


def _inspect_frame(runtime, detector, frame, *, allow_choice_ocr: bool = True) -> _FrameState:
    has_bubble = bool(detector._has_cream_bubble_body(frame))
    hit = detector.detect(frame)
    # 必须先确认暖米白对话气泡存在（与 DialogueDetector.detect 同契约），
    # 否则大世界 `[F] 友邻` 深色胶囊（落在 CHOICE_ROI 内）和地面纹理会被误判为选项/三圆点，导致卡死不按交互键。
    if not has_bubble and hit is None:
        return _FrameState(has_bubble=False, pills=(), waiting_dots=False, hit=None, choices=())

    pills = tuple(_normalize_box(b) for b in detector._find_choice_pills(frame))
    waiting_dots = bool(detector._has_waiting_dots(frame))

    if waiting_dots and not pills:
        choices: tuple[ChoiceItem, ...] = ()
    elif pills or allow_choice_ocr:
        choices = tuple(collect_dialogue_choices(runtime, detector, frame, pills=pills, allow_roi_fallback=allow_choice_ocr))
    else:
        choices = ()
    return _FrameState(has_bubble=has_bubble, pills=pills, waiting_dots=waiting_dots, hit=hit, choices=choices)


def _is_main_hud_safe(runtime, frame) -> bool:
    ui = getattr(runtime, "ui", None)
    if ui is None or not hasattr(ui, "is_main_hud"):
        return False
    return bool(ui.is_main_hud(frame=frame))


def _has_text_input_modal_body(frame) -> bool:
    """快速检测画面中央「请输入」暖米白椭圆主体（普通对话气泡位于底部 y=535..680，零 OCR 开销）。"""
    shape = getattr(frame, "shape", None)
    if shape is not None and getattr(frame, "ndim", 0) == 3 and len(shape) >= 2:
        rx, ry, rw, rh = TEXT_INPUT_MODAL_ROI
        if shape[0] < ry + rh or shape[1] < rx + rw:
            return False
        roi = frame[ry : ry + rh, rx : rx + rw]
        b, g, r = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
        cream = (r >= 220) & (g >= 210) & (b >= 175) & (r >= b)
        return float(cream.mean()) >= TEXT_INPUT_MODAL_CREAM_RATIO
    return bool(getattr(frame, "text_input_modal", False))


def _find_text_input_cancel_box(runtime, frame) -> tuple[int, int, int, int] | None:
    """识别自由文本输入弹窗（「请输入」+「取消」/「确认」），命中则返回「取消」按钮框。"""
    if not _has_text_input_modal_body(frame):
        return None
    btn_hits = runtime.ocr(roi=TEXT_INPUT_BUTTONS_ROI, frame=frame)
    cancel_box: tuple[int, int, int, int] | None = None
    has_confirm = False
    for hit in btn_hits:
        text = _compact_text(getattr(hit, "text", ""))
        if not text:
            continue
        if "取消" in text and "取消寻找" not in text and "取消追踪" not in text:
            cancel_box = _normalize_box(hit.box)
        if "确认" in text or "确定" in text:
            has_confirm = True
    if cancel_box is None:
        return None
    if not has_confirm:
        hdr_hits = runtime.ocr(roi=TEXT_INPUT_HEADER_ROI, frame=frame)
        has_header = any(
            ("输入" in _compact_text(getattr(h, "text", "")) or "请入" in _compact_text(getattr(h, "text", "")))
            for h in hdr_hits
        )
        if not has_header:
            return None
    return cancel_box


def _name_matches_interact_text(text: str, candidate: str) -> bool:
    compact = _compact_text(text)
    target = _compact_text(candidate)
    if not compact or not target:
        return False
    if target.casefold() in compact.casefold():
        return True
    if len(target) >= 3:
        return target[:2] in compact or target[-2:] in compact
    return False


def _check_dialogue_speaker(
    runtime,
    frame,
    candidates: Sequence[str],
) -> tuple[Literal["match", "other", "unknown"], str]:
    """校验当前已开对话气泡名牌：仅在明确识别出非目标友邻时返回 `other`，OCR 为空/无名牌返回 `unknown`。"""
    ocr_fn = getattr(runtime, "ocr", None)
    if not callable(ocr_fn) or not candidates:
        return ("unknown", "")
    hits = ocr_fn(roi=DIALOGUE_SPEAKER_ROI, frame=frame)
    texts = [str(getattr(h, "text", "")).strip() for h in (hits or ()) if str(getattr(h, "text", "")).strip()]
    if not texts:
        return ("unknown", "")
    for text in texts:
        for cand in candidates:
            if _name_matches_interact_text(text, cand):
                return ("match", text)
    target_set = {_compact_text(c) for c in candidates if _compact_text(c)}
    for text in texts:
        compact = _compact_text(text)
        for known in _KNOWN_RESIDENT_NAMES:
            if known not in target_set and known in compact:
                return ("other", known)
    for text in texts:
        compact = _compact_text(text)
        if any(ch in _SPEAKER_SENTENCE_PUNCT for ch in compact):
            continue
        cleaned = compact.strip("[]【】()（）·:：-—「」『』")
        if cleaned not in _NON_SPEAKER_LABELS and _CJK_SPEAKER_RE.match(cleaned):
            return ("other", cleaned)
    return ("unknown", "")


def _match_nearby_interact(navigator, frame, candidates: Sequence[str], *, runtime=None, detector=None) -> str | None:
    for name in candidates:
        if navigator.detect_target_interact(frame, name):
            return name
    # 兜底：若阴影背景或自定义交互键导致 `interact_f.png` 模板未命中，
    # 检查大世界交互列（已知无暖米白对话气泡）中的深色胶囊文本是否命中目标友邻名。
    if runtime is None or detector is None or not hasattr(detector, "_find_choice_pills"):
        return None
    for raw_box in detector._find_choice_pills(frame):
        px, py, pw, ph = _normalize_box(raw_box)
        if not (INTERACT_PILL_X_MIN <= px <= INTERACT_PILL_X_MAX and INTERACT_PILL_Y_MIN <= py <= INTERACT_PILL_Y_MAX):
            continue
        if pw < 85 or not (28 <= ph <= 72):
            continue
        hits = runtime.ocr(roi=_padded_roi((px, py, pw, ph)), frame=frame)
        combined = "".join(str(h.text).strip() for h in hits if str(h.text).strip())
        if not combined or _is_chat_text(combined) or _is_submenu_text(combined) or _is_exit_text(combined):
            continue
        for name in candidates:
            if _name_matches_interact_text(combined, name):
                return name
    return None


def _try_open_nearby_dialogue(
    runtime,
    navigator,
    detector,
    candidates: Sequence[str],
    *,
    wait_s: float,
    clock: Callable[[], float],
) -> Literal["in_dialogue", "not_found", "wrong_dialogue", "stopped"]:
    deadline = clock() + max(0.0, wait_s)
    interact_attempts = 0
    last_interact_at = -1e9
    hud_before_interact = False
    modal_cancel_attempts = 0
    wrong_speaker_exits = 0
    while True:
        if runtime.stopped:
            return "stopped"
        frame = runtime.capture()
        state = _inspect_frame(runtime, detector, frame, allow_choice_ocr=True)
        if runtime.stopped:
            return "stopped"
        if state.in_dialogue:
            speaker_status, speaker = _check_dialogue_speaker(runtime, frame, candidates)
            if runtime.stopped:
                return "stopped"
            if speaker_status == "other":
                runtime.log(
                    f"【自动找友邻聊天】检测到当前对话为非目标友邻「{speaker}」（目标「{candidates[0]}」），拒绝接管。"
                )
                if wrong_speaker_exits < 1 and _wait_dialogue_exit(runtime, detector, clock=clock):
                    if runtime.stopped:
                        return "stopped"
                    wrong_speaker_exits += 1
                    deadline = max(deadline, clock() + max(0.0, wait_s))
                    continue
                return "stopped" if runtime.stopped else "wrong_dialogue"
            return "in_dialogue"
        cancel_box = _find_text_input_cancel_box(runtime, frame)
        if runtime.stopped:
            return "stopped"
        if cancel_box is not None and modal_cancel_attempts < MAX_MODAL_CANCEL_RETRIES:
            modal_cancel_attempts += 1
            runtime.click_box(cancel_box, post_delay=CHOICE_CLICK_DELAY_S)
            runtime.log("【自动找友邻聊天】检测到文本输入弹窗，点击「取消」跳过。")
            deadline = max(deadline, clock() + 1.8)
            continue
        matched = _match_nearby_interact(navigator, frame, candidates, runtime=runtime, detector=detector)
        if runtime.stopped:
            return "stopped"
        if matched is not None:
            if interact_attempts > 0 and (clock() - last_interact_at) < INTERACT_RETRY_COOLDOWN_S:
                runtime.sleep(POLL_INTERVAL_S)
                continue
            if interact_attempts >= MAX_INTERACT_RETRIES:
                return "not_found"
            interact_attempts += 1
            # 立刻按交互键，再基于已截取的按前帧判定 HUD 状态并打同步日志（消除 ~425ms+100ms IPC 延迟）。
            runtime.press_key("interact", post_delay=INTERACT_POST_DELAY_S)
            hud_before_interact = _is_main_hud_safe(runtime, frame)
            runtime.log(f"【自动找友邻聊天】检测到面前友邻「{matched}」，按交互键发起对话（第 {interact_attempts} 次）。")
            last_interact_at = clock()
            deadline = max(deadline, last_interact_at + POST_INTERACT_WAIT_S)
            continue
        if interact_attempts > 0:
            # 主界面 HUD 消失代表进入对话镜头转场，拉长等待上限但保持高频轮询以便气泡一出即返回。
            if hud_before_interact and not _is_main_hud_safe(runtime, frame):
                deadline = max(deadline, last_interact_at + POST_INTERACT_TRANSITION_WAIT_S)
            if clock() < deadline:
                runtime.sleep(POLL_INTERVAL_S)
                continue
        if clock() >= deadline:
            return "not_found"
        runtime.sleep(POLL_INTERVAL_S)


def _wait_dialogue_exit(
    runtime,
    detector,
    *,
    clock: Callable[[], float],
    timeout_s: float = EXIT_WAIT_TIMEOUT_S,
) -> bool:
    """等待对话完全退回大世界；若从二级菜单退回一级菜单（如出现「晚点再聊。」），自动补点退出。"""
    start_at = clock()
    base_timeout = max(0.0, timeout_s)
    deadline = start_at + base_timeout
    hard_deadline = start_at + max(base_timeout, min(EXIT_WAIT_HARD_TIMEOUT_S, base_timeout * 3.0))
    absent_frames = 0
    last_exit_click_at = -1e9
    exit_clicks = 0
    last_click_key: tuple[str, tuple[int, int, int, int]] | None = None
    same_click_streak = 0
    empty_pill_ocr_retries = 0
    while clock() < deadline and clock() < hard_deadline:
        if runtime.stopped:
            return False
        frame = runtime.capture()
        state = _inspect_frame(runtime, detector, frame, allow_choice_ocr=True)
        if runtime.stopped:
            return False
        if state.in_dialogue:
            absent_frames = 0
            if state.pills and not state.choices:
                # 看到选项胶囊却 OCR 全空时禁止发 skip（MouseLeft 可能盲点未知选项），短暂重试后退出。
                empty_pill_ocr_retries += 1
                if empty_pill_ocr_retries > MAX_EMPTY_PILL_OCR_RETRIES:
                    return False
                runtime.sleep(POLL_INTERVAL_S)
                continue
            empty_pill_ocr_retries = 0
            exit_choice = next((c for c in state.choices if _is_exit_text(c.text)), None)
            now = clock()
            if exit_choice is not None and (now - last_exit_click_at) >= CHOICE_CLICK_DELAY_S:
                click_key = ("exit", exit_choice.box)
                next_streak = same_click_streak + 1 if click_key == last_click_key else 1
                if exit_clicks >= MAX_EXIT_CLICK_ATTEMPTS or next_streak > MAX_CONSECUTIVE_SAME_EXIT_CLICKS:
                    return False
                exit_clicks += 1
                last_click_key = click_key
                same_click_streak = next_streak
                last_exit_click_at = now
                runtime.click_box(exit_choice.box, post_delay=CHOICE_CLICK_DELAY_S)
                deadline = min(hard_deadline, max(deadline, clock() + 1.5))
                continue
            if not state.choices and not state.pills and not state.waiting_dots and (state.has_bubble or state.hit is not None):
                runtime.press_key("skip", post_delay=SKIP_POST_DELAY_S)
                continue
            runtime.sleep(WAITING_DOTS_SLEEP_S if state.waiting_dots else POLL_INTERVAL_S)
            continue
        empty_pill_ocr_retries = 0
        cancel_box = _find_text_input_cancel_box(runtime, frame)
        if runtime.stopped:
            return False
        if cancel_box is not None:
            absent_frames = 0
            now = clock()
            if (now - last_exit_click_at) >= CHOICE_CLICK_DELAY_S:
                click_key = ("cancel", cancel_box)
                next_streak = same_click_streak + 1 if click_key == last_click_key else 1
                if exit_clicks >= MAX_EXIT_CLICK_ATTEMPTS or next_streak > MAX_CONSECUTIVE_SAME_EXIT_CLICKS:
                    return False
                exit_clicks += 1
                last_click_key = click_key
                same_click_streak = next_streak
                last_exit_click_at = now
                runtime.click_box(cancel_box, post_delay=CHOICE_CLICK_DELAY_S)
                deadline = min(hard_deadline, max(deadline, clock() + 1.5))
            else:
                runtime.sleep(POLL_INTERVAL_S)
            continue
        if _is_main_hud_safe(runtime, frame):
            return True
        absent_frames += 1
        if absent_frames >= DIALOGUE_EXIT_CONFIRM_FRAMES:
            return True
        runtime.sleep(POLL_INTERVAL_S)
    return False


def _track_and_navigate(
    runtime,
    navigator,
    tracker,
    config: NpcChatConfig,
) -> bool:
    matched_name: str | None = None
    primary = config.target_candidates[0]
    aliases = config.target_candidates[1:]
    try:
        if aliases:
            try:
                ok = bool(tracker(runtime, primary, category="友邻", aliases=aliases))
            except TypeError:
                ok = False
                for candidate in config.target_candidates:
                    if runtime.stopped:
                        return False
                    if tracker(runtime, candidate, category="友邻"):
                        matched_name = candidate
                        ok = True
                        break
            if ok and matched_name is None:
                matched_name = primary
        elif tracker(runtime, primary, category="友邻"):
            matched_name = primary
    except (TaskStopped, GameWindowClosed):
        raise
    except NavigationError as err:
        runtime.log(f"【自动找友邻聊天】地图追踪「{primary}」异常：{err}")
    if matched_name is None:
        return False

    other_candidates = tuple(c for c in config.target_candidates if c != matched_name)
    try:
        if other_candidates:
            try:
                return bool(navigator.navigate_to(matched_name, timeout_s=config.nav_timeout_s, aliases=other_candidates))
            except TypeError:
                return bool(navigator.navigate_to(matched_name, timeout_s=config.nav_timeout_s))
        return bool(navigator.navigate_to(matched_name, timeout_s=config.nav_timeout_s))
    except (TaskStopped, GameWindowClosed):
        raise
    except NavigationError as err:
        runtime.log(f"【自动找友邻聊天】寻路前往「{matched_name}」异常：{err}")
        return False


def _format_summary(config: NpcChatConfig, completed_rounds: int, reason: str) -> str:
    goal = "持续循环" if config.max_rounds == 0 else f"{config.max_rounds} 轮"
    return (
        f"【自动找友邻聊天】结束：目标「{config.target_name}」，"
        f"已完成 {completed_rounds} 轮（目标：{goal}），原因：{reason.rstrip('。')}。"
    )


def _indoor_nav_hint(target_name: str) -> str:
    return (
        f"连续 {MAX_CONSECUTIVE_NAV_FAILURES} 次未能定位/寻路到「{target_name}」。"
        "若当前在室内、友邻不在本星球或超出地图首屏 9 个头像槽，请先走到友邻面前并切换为「仅原地聊天」模式"
    )


@dataclass
class _SessionProgress:
    completed_rounds: int
    consecutive_unavailable: int
    stop: bool = False
    succeeded: bool = False
    exit_reason: str = ""


def _run_dialogue_session(
    runtime,
    detector,
    config: NpcChatConfig,
    *,
    completed_rounds: int,
    consecutive_unavailable: int,
    clock: Callable[[], float],
    avoided_replies: set[str] | None = None,
) -> _SessionProgress:
    """推进单次对话会话（兼容情形 β 菜单直连多轮与情形 α 每轮退回主界面）。"""
    prog = _SessionProgress(completed_rounds, consecutive_unavailable)
    session_avoided = avoided_replies if avoided_replies is not None else set()
    chat_option_clicked = False
    submenu_clicked = False
    submenu_entered = False
    progressed_after_choice = False
    last_choice_click_at = -1e9
    last_reply_key = ""
    last_reply_at = -1e9
    last_none_log_at = -1e9
    no_dialogue_frames = 0
    consecutive_modal_cancels = 0
    empty_pill_ocr_retries = 0
    start_now = clock()
    round_deadline = start_now + config.round_timeout_s
    round_hard_deadline = start_now + config.round_timeout_s * 2.0

    def _stopped_progress() -> _SessionProgress:
        prog.stop = True
        prog.exit_reason = "收到手动停止信号"
        prog.succeeded = config.max_rounds == 0 and prog.completed_rounds > 0
        return prog

    while True:
        if runtime.stopped:
            return _stopped_progress()
        now_tick = clock()
        if now_tick >= round_deadline or now_tick >= round_hard_deadline:
            prog.stop = True
            prog.exit_reason = f"单轮对话超过 {config.round_timeout_s:.0f} 秒未完成，已安全停止"
            return prog

        frame = runtime.capture()
        state = _inspect_frame(runtime, detector, frame, allow_choice_ocr=True)
        # OCR 耗时期间可能触发手动停止，动作派发前先复查避免补发点击或误增轮次。
        if runtime.stopped:
            return _stopped_progress()

        # 三圆点等待动画期间视为仍在对话中，不按 skip、不计消失帧。
        if state.waiting_dots and not state.choices:
            no_dialogue_frames = 0
            consecutive_modal_cancels = 0
            empty_pill_ocr_retries = 0
            if chat_option_clicked:
                progressed_after_choice = True
            runtime.sleep(WAITING_DOTS_SLEEP_S)
            continue

        if state.choices:
            no_dialogue_frames = 0
            consecutive_modal_cancels = 0
            empty_pill_ocr_retries = 0
            # 若当前轮已完成，总轮数将变为 completed_rounds + 1。
            next_needed = (
                config.max_rounds == 0
                or (prog.completed_rounds + (1 if chat_option_clicked else 0)) < config.max_rounds
            )
            decision = select_dialogue_choice(
                state.choices,
                chat_option_clicked=chat_option_clicked,
                progressed_after_choice=progressed_after_choice,
                need_more_rounds=next_needed,
                submenu_clicked=submenu_clicked,
                submenu_entered=submenu_entered,
                ignored_names=config.target_candidates,
                avoided_replies=tuple(session_avoided),
            )

            if decision.action in ("enter_submenu", "complete_and_enter_submenu") and decision.choice is not None:
                last_reply_key = ""
                if decision.action == "complete_and_enter_submenu":
                    prog.completed_rounds += 1
                    runtime.log(
                        f"【自动找友邻聊天】已完成第 {prog.completed_rounds} 轮"
                        f"（回到一级菜单，点击「{decision.choice.text}」继续下一轮）。"
                    )
                else:
                    runtime.log(f"【自动找友邻聊天】点击一级入口「{decision.choice.text}」进入子菜单。")
                prog.consecutive_unavailable = 0
                chat_option_clicked = False
                progressed_after_choice = False
                submenu_clicked = True
                submenu_entered = True
                last_choice_click_at = clock()
                if decision.action == "complete_and_enter_submenu":
                    round_hard_deadline = last_choice_click_at + config.round_timeout_s * 2.0
                round_deadline = min(round_hard_deadline, last_choice_click_at + config.round_timeout_s)
                runtime.click_box(decision.choice.box, post_delay=CHOICE_CLICK_DELAY_S)
                continue

            if decision.action in ("click_chat", "complete_and_click_chat") and decision.choice is not None:
                last_reply_key = ""
                if decision.action == "complete_and_click_chat":
                    prog.completed_rounds += 1
                    runtime.log(f"【自动找友邻聊天】已完成第 {prog.completed_rounds} 轮（菜单直连继续下一轮）。")
                else:
                    runtime.log(f"【自动找友邻聊天】点击聊天入口「{decision.choice.text}」。")
                prog.consecutive_unavailable = 0
                chat_option_clicked = True
                submenu_clicked = False
                submenu_entered = False
                progressed_after_choice = False
                last_choice_click_at = clock()
                if decision.action == "complete_and_click_chat":
                    round_hard_deadline = last_choice_click_at + config.round_timeout_s * 2.0
                round_deadline = min(round_hard_deadline, last_choice_click_at + config.round_timeout_s)
                runtime.click_box(decision.choice.box, post_delay=CHOICE_CLICK_DELAY_S)
                continue

            if decision.action == "wait":
                now = clock()
                if decision.choice is not None and (now - last_choice_click_at) >= CHOICE_RECLICK_COOLDOWN_S:
                    last_choice_click_at = now
                    runtime.click_box(decision.choice.box, post_delay=CHOICE_CLICK_DELAY_S)
                else:
                    runtime.sleep(POLL_INTERVAL_S)
                continue

            if decision.action == "click_reply" and decision.choice is not None:
                if chat_option_clicked:
                    progressed_after_choice = True
                submenu_clicked = False
                last_reply_key = _reply_key(decision.choice.text)
                last_reply_at = clock()
                runtime.log(f"【自动找友邻聊天】点击回复选项「{decision.choice.text}」。")
                runtime.click_box(decision.choice.box, post_delay=CHOICE_CLICK_DELAY_S)
                continue

            if decision.action == "complete_and_exit":
                prog.completed_rounds += 1
                runtime.log(f"【自动找友邻聊天】已完成第 {prog.completed_rounds} 轮，准备退出对话。")
                if decision.choice is not None:
                    runtime.click_box(decision.choice.box, post_delay=CHOICE_CLICK_DELAY_S)
                    _wait_dialogue_exit(runtime, detector, clock=clock)
                if config.max_rounds > 0 and prog.completed_rounds >= config.max_rounds:
                    prog.stop = True
                    prog.succeeded = True
                    prog.exit_reason = f"已完成目标 {prog.completed_rounds}/{config.max_rounds} 轮聊天"
                else:
                    # 尚未达标却在主菜单失去聊天入口，计一次不可用后退出本会话复查。
                    prog.consecutive_unavailable += 1
                    if prog.consecutive_unavailable >= MAX_CONSECUTIVE_UNAVAILABLE:
                        prog.stop = True
                        prog.exit_reason = f"连续 {MAX_CONSECUTIVE_UNAVAILABLE} 轮对话菜单中未发现聊天入口"
                return prog

            if decision.action == "exit_unavailable":
                prog.consecutive_unavailable += 1
                runtime.log(
                    f"【自动找友邻聊天】未发现「找你聊天」类选项（连续第 {prog.consecutive_unavailable} 次）："
                    f"{decision.reason}"
                )
                if decision.choice is not None:
                    runtime.click_box(decision.choice.box, post_delay=CHOICE_CLICK_DELAY_S)
                    _wait_dialogue_exit(runtime, detector, clock=clock)
                if prog.consecutive_unavailable >= MAX_CONSECUTIVE_UNAVAILABLE:
                    prog.stop = True
                    prog.exit_reason = f"连续 {MAX_CONSECUTIVE_UNAVAILABLE} 轮对话菜单中未发现聊天入口"
                return prog

            now = clock()
            if (now - last_none_log_at) >= 3.0:
                last_none_log_at = now
                labels = [c.text for c in state.choices]
                runtime.log(f"【自动找友邻聊天】当前选项未匹配安全动作（{decision.reason}）：{labels}")
            runtime.sleep(POLL_INTERVAL_S)
            continue

        # 自由文本输入弹窗（「请输入」+「取消」/「确认」）：直接点「取消」跳过，并记住刚触发弹窗的回复文案。
        cancel_box = _find_text_input_cancel_box(runtime, frame)
        if runtime.stopped:
            return _stopped_progress()
        if cancel_box is not None:
            no_dialogue_frames = 0
            empty_pill_ocr_retries = 0
            if chat_option_clicked:
                progressed_after_choice = True
            submenu_clicked = False
            now = clock()
            learned = ""
            if last_reply_key and (now - last_reply_at) <= AVOID_REPLY_WINDOW_S and last_reply_key not in session_avoided:
                session_avoided.add(last_reply_key)
                learned = last_reply_key
            if (now - last_choice_click_at) >= CHOICE_CLICK_DELAY_S:
                if consecutive_modal_cancels >= MAX_MODAL_CANCEL_RETRIES:
                    prog.stop = True
                    prog.succeeded = False
                    prog.exit_reason = f"连续 {MAX_MODAL_CANCEL_RETRIES} 次点击文本输入弹窗「取消」未关闭，已安全停止"
                    runtime.log(f"【自动找友邻聊天】{prog.exit_reason}。")
                    return prog
                consecutive_modal_cancels += 1
                last_choice_click_at = now
                # 不重置 round_deadline，防止无响应弹窗无限续命。
                runtime.click_box(cancel_box, post_delay=CHOICE_CLICK_DELAY_S)
                if learned:
                    runtime.log(f"【自动找友邻聊天】检测到文本输入弹窗，点击「取消」跳过（后续将避开选项「{learned}」）。")
                else:
                    runtime.log("【自动找友邻聊天】检测到文本输入弹窗，点击「取消」跳过。")
            else:
                runtime.sleep(POLL_INTERVAL_S)
            continue

        # 检测到选项胶囊但 OCR 全空：严禁发 skip（MouseLeft 绑定会盲点未知选项），重试 OCR 仍全空则安全退出。
        if state.pills:
            no_dialogue_frames = 0
            consecutive_modal_cancels = 0
            empty_pill_ocr_retries += 1
            if empty_pill_ocr_retries > MAX_EMPTY_PILL_OCR_RETRIES:
                prog.stop = True
                prog.succeeded = False
                prog.exit_reason = f"检测到对话选项胶囊但连续 {MAX_EMPTY_PILL_OCR_RETRIES} 次 OCR 为空，为防误点已安全停止"
                runtime.log(f"【自动找友邻聊天】{prog.exit_reason}。")
                return prog
            runtime.sleep(POLL_INTERVAL_S)
            continue

        # 无选项胶囊：仍在米白气泡中则按 skip 推进（兼容 F / Space / MouseLeft）。
        if state.has_bubble or state.hit is not None:
            no_dialogue_frames = 0
            consecutive_modal_cancels = 0
            empty_pill_ocr_retries = 0
            if chat_option_clicked:
                progressed_after_choice = True
            submenu_clicked = False
            runtime.press_key("skip", post_delay=SKIP_POST_DELAY_S)
            continue

        # 仅在确认无气泡/选项/三圆点后才检查主界面 HUD，避免对话正文提到「地图/手机」误判退出。
        no_dialogue_frames = DIALOGUE_EXIT_CONFIRM_FRAMES if _is_main_hud_safe(runtime, frame) else no_dialogue_frames + 1
        if runtime.stopped:
            return prog
        if no_dialogue_frames >= DIALOGUE_EXIT_CONFIRM_FRAMES:
            if chat_option_clicked:
                prog.completed_rounds += 1
                prog.consecutive_unavailable = 0
                runtime.log(f"【自动找友邻聊天】已完成第 {prog.completed_rounds} 轮（已回到主界面）。")
            return prog

        runtime.sleep(POLL_INTERVAL_S)


def run_npc_chat(
    runtime,
    config: NpcChatConfig,
    *,
    navigator,
    detector,
    tracker,
    clock: Callable[[], float] = wall_time.monotonic,
) -> NpcChatResult:
    """执行自动循环找指定友邻聊天状态机（支持室外寻路、室内原地、菜单直连与退回主界面复用）。"""
    completed_rounds = 0
    nav_attempts = 0
    consecutive_nav_failures = 0
    consecutive_unavailable = 0
    skip_next_reacquire_wait = False
    avoided_replies: set[str] = set()
    exit_reason = ""
    succeeded = False

    goal_text = "持续循环（手动停止）" if config.max_rounds == 0 else f"{config.max_rounds} 轮"
    runtime.log(f"【自动找友邻聊天】启动：目标「{config.target_name}」，计划 {goal_text}，定位模式={config.nav_mode}。")

    try:
        while True:
            if runtime.stopped:
                exit_reason = "收到手动停止信号"
                succeeded = config.max_rounds == 0 and completed_rounds > 0
                break
            if config.max_rounds > 0 and completed_rounds >= config.max_rounds:
                exit_reason = f"已完成目标 {completed_rounds}/{config.max_rounds} 轮聊天"
                succeeded = True
                break

            # 优先复用已在对话中或面前的 [F] <target_name>，避免每轮重复开地图。
            probe_wait_s = 0.0 if skip_next_reacquire_wait else config.reacquire_wait_s
            skip_next_reacquire_wait = False
            probe = _try_open_nearby_dialogue(
                runtime, navigator, detector, config.target_candidates,
                wait_s=probe_wait_s, clock=clock,
            )
            if probe == "stopped":
                exit_reason = "收到手动停止信号"
                succeeded = config.max_rounds == 0 and completed_rounds > 0
                break
            if probe == "wrong_dialogue":
                exit_reason = f"当前处于非目标友邻对话中且未能安全退出，已中止（目标「{config.target_name}」）"
                succeeded = False
                break

            if probe == "not_found":
                if config.nav_mode == "nearby_only":
                    succeeded = completed_rounds > 0
                    exit_reason = (
                        f"附近未再检测到 [F] {config.target_name}（仅原地模式，已安全结束）"
                        if completed_rounds > 0
                        else f"附近未检测到 [F] {config.target_name}，请靠近友邻后重试（当前为仅原地模式）"
                    )
                    break

                def _recheck_dialogue_compatible() -> Literal["none", "ok", "wrong", "stopped"]:
                    recheck_frame = runtime.capture()
                    if not _inspect_frame(runtime, detector, recheck_frame, allow_choice_ocr=False).in_dialogue:
                        return "stopped" if runtime.stopped else "none"
                    status, speaker = _check_dialogue_speaker(runtime, recheck_frame, config.target_candidates)
                    if runtime.stopped:
                        return "stopped"
                    if status == "other":
                        runtime.log(
                            f"【自动找友邻聊天】检测到当前对话为非目标友邻「{speaker}」（目标「{config.target_name}」），拒绝接管。"
                        )
                        if _wait_dialogue_exit(runtime, detector, clock=clock):
                            return "stopped" if runtime.stopped else "none"
                        return "stopped" if runtime.stopped else "wrong"
                    return "ok"

                # 开地图寻路前再补检一帧，防止慢淡入/转场完成的对话被误切去开地图；非目标友邻拒绝接管。
                pre_nav = _recheck_dialogue_compatible()
                if pre_nav == "stopped":
                    exit_reason = "收到手动停止信号"
                    succeeded = config.max_rounds == 0 and completed_rounds > 0
                    break
                if pre_nav == "wrong":
                    exit_reason = f"当前处于非目标友邻对话中且未能安全退出，已中止（目标「{config.target_name}」）"
                    succeeded = False
                    break
                if pre_nav == "none":
                    nav_attempts += 1
                    runtime.log(f"【自动找友邻聊天】附近未见「{config.target_name}」，启动地图信标寻路（第 {nav_attempts} 次）……")
                    if not _track_and_navigate(runtime, navigator, tracker, config):
                        # 寻路返回 False（如 open_map 对话保护）时补检是否已进目标对话，命中则不计失败。
                        post_fail = _recheck_dialogue_compatible()
                        if post_fail == "stopped":
                            exit_reason = "收到手动停止信号"
                            succeeded = config.max_rounds == 0 and completed_rounds > 0
                            break
                        if post_fail == "wrong":
                            exit_reason = f"当前处于非目标友邻对话中且未能安全退出，已中止（目标「{config.target_name}」）"
                            succeeded = False
                            break
                        if post_fail == "none":
                            consecutive_nav_failures += 1
                            if consecutive_nav_failures >= MAX_CONSECUTIVE_NAV_FAILURES:
                                exit_reason = _indoor_nav_hint(config.target_name)
                                break
                            runtime.sleep(POLL_INTERVAL_S)
                            continue
                    else:
                        opened = _try_open_nearby_dialogue(
                            runtime, navigator, detector, config.target_candidates,
                            wait_s=config.reacquire_wait_s, clock=clock,
                        )
                        if opened == "stopped":
                            exit_reason = "收到手动停止信号"
                            succeeded = config.max_rounds == 0 and completed_rounds > 0
                            break
                        if opened == "wrong_dialogue":
                            exit_reason = f"当前处于非目标友邻对话中且未能安全退出，已中止（目标「{config.target_name}」）"
                            succeeded = False
                            break
                        if opened == "not_found":
                            consecutive_nav_failures += 1
                            if consecutive_nav_failures >= MAX_CONSECUTIVE_NAV_FAILURES:
                                exit_reason = _indoor_nav_hint(config.target_name)
                                break
                            # 刚等完一轮 reacquire_wait_s，下轮首检跳过空等避免 5s 发呆。
                            skip_next_reacquire_wait = True
                            continue

            consecutive_nav_failures = 0
            prog = _run_dialogue_session(
                runtime, detector, config,
                completed_rounds=completed_rounds,
                consecutive_unavailable=consecutive_unavailable,
                clock=clock,
                avoided_replies=avoided_replies,
            )
            completed_rounds = prog.completed_rounds
            consecutive_unavailable = prog.consecutive_unavailable
            if prog.stop:
                exit_reason = prog.exit_reason
                succeeded = prog.succeeded
                break
    except TaskStopped:
        runtime.log(_format_summary(config, completed_rounds, "收到手动停止信号"))
        raise

    runtime.log(_format_summary(config, completed_rounds, exit_reason))
    return NpcChatResult(succeeded, config.target_name, completed_rounds, exit_reason, nav_attempts)


@agent_action("maapetit.npc_chat")
class NpcChatAction(CustomAction):
    """Automatic cyclic chat with a chosen villager (overworld nav or nearby-only)."""

    def run(self, context, argv):
        from maapetit.agent.daily.exploration import DialogueDetector
        from maapetit.agent.daily.runtime import Runtime
        from maapetit.agent.navigation.beacon_nav import BeaconNavigator, start_map_tracking

        runtime = Runtime(context, allow_background=False)
        try:
            config = parse_npc_chat_params(argv.custom_action_param)
        except ValueError as err:
            runtime.log(f"【自动找友邻聊天】参数无效：{err}")
            return False

        result = run_npc_chat(
            runtime,
            config,
            navigator=BeaconNavigator(runtime),
            detector=DialogueDetector(),
            tracker=start_map_tracking,
        )
        return result.succeeded
