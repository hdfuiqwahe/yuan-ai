import os
os.environ["PYTHONIOENCODING"] = "utf-8"

import streamlit as st
from openai import OpenAI
import time
import json
import datetime
import base64
import re
import uuid
import difflib
import requests 
import urllib.parse 
from PIL import Image 
import io           
import random 
import inspect 
from functools import lru_cache 
import hashlib

try:
    import edge_tts
except ImportError:
    edge_tts = None

import asyncio

# ================= 1. 读取 API 与 云备份配置 =================
# 🔌 LLM 后端可切换：任何「OpenAI 兼容」的服务都能接（DeepSeek / 硅基流动 / 阿里百炼 / 智谱 /
#    月之暗面 / 本地 Ollama、LM Studio…）。不设 LLM_* 变量时，仍然走默认的 DeepSeek，行为不变。
LLM_PROVIDER_NAME = os.getenv("LLM_PROVIDER_NAME", "DeepSeek").strip() or "DeepSeek"
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com").strip() or "https://api.deepseek.com"
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat").strip() or "deepseek-chat"

def _get_secret(name):
    """读取 Streamlit Secrets（本地 .streamlit/secrets.toml 或云端 Secrets 都支持）。"""
    try:
        return str(st.secrets.get(name, "") or "").strip()
    except Exception:
        return ""

RAW_API_KEY = (os.getenv("LLM_API_KEY", "") or os.getenv("DEEPSEEK_API_KEY", "")
               or _get_secret("LLM_API_KEY") or _get_secret("DEEPSEEK_API_KEY"))
API_KEY = RAW_API_KEY.encode("ascii", "ignore").decode("ascii") if RAW_API_KEY else ""

ZHIPU_API_KEY = os.getenv("ZHIPU_API_KEY", "") or _get_secret("ZHIPU_API_KEY")
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "") or _get_secret("GITHUB_TOKEN")
GITHUB_REPO = os.getenv("GITHUB_REPO", "") or _get_secret("GITHUB_REPO")

if not API_KEY:
    st.error(f"⚠️ 找不到 **{LLM_PROVIDER_NAME}** 的 API Key。"
             "请设置 `LLM_API_KEY`（或 `DEEPSEEK_API_KEY`），检查云平台的 Secrets 设置。")
    st.stop()

client = OpenAI(api_key=API_KEY, base_url=LLM_BASE_URL)
client_vision = OpenAI(api_key=ZHIPU_API_KEY, base_url="https://open.bigmodel.cn/api/paas/v4/") if ZHIPU_API_KEY else None

# ================= 2. 核心时间函数 =================
def get_bj_time():
    # 北京时间固定 UTC+8，用带时区的时间，避免 utcnow() 的废弃告警
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))

# 一天里每个时段该有的状态：她说的话必须对得上现在几点
TIME_SLOTS = [
    (5, 8, "清晨", "天刚亮，语气轻一点。可以提早饭、晨光、出门；除非宝宝刚说自己熬了通宵，否则别提睡觉。"),
    (8, 11, "上午", "上午各自在忙。可以说工作、上课、早饭，语气利落些。绝对禁止说“该睡了/睡觉/晚安”。"),
    (11, 13, "中午", "午饭时间。可以问他吃了什么、要不要午休，别催他睡。"),
    (13, 17, "下午", "下午容易犯困。可以撒娇说困、提下午茶、问他忙不忙。绝对禁止说“该睡了/去睡吧/晚安”，除非宝宝自己说在熬夜补觉。"),
    (17, 19, "傍晚", "下班/放学时间。可以问今天累不累、晚饭吃什么，别催睡。"),
    (19, 22, "晚上", "晚上放松。聊今天的事、看剧、散步都行；只有宝宝说要睡，才顺着说早点休息。"),
    (22, 23, "夜里", "开始犯困了。可以提醒他早点休息，但别急着赶他睡。"),
    (23, 24, "深夜", "深夜了，温声细语哄宝宝去睡觉。"),
    (0, 5, "深夜", "凌晨了，心疼宝宝熬夜，哄他睡；自己也困。"),
]

def get_time_slot(hour):
    for start, end, name, rule in TIME_SLOTS:
        if start <= hour < end:
            return name, rule
    return "夜里", "按当前时间自然说话。"

def _parse_msg_time(t, now=None):
    """解析消息时间：老记录是 %Y-%m-%d %H:%M，现在存的是 %m-%d %H:%M"""
    s = str(t or "").strip()
    if not s:
        return None
    now = now or get_bj_time()
    # 没有年份的格式补上当前年份再解析，避免 strptime 的歧义告警
    candidates = [
        (s, "%Y-%m-%d %H:%M", True),
        (s, "%Y-%m-%d %H:%M:%S", True),
        (f"{now.year}-{s}", "%Y-%m-%d %H:%M", False),
        (f"{now.year}-{s}", "%Y-%m-%d %H:%M:%S", False),
    ]
    for text, fmt, has_year in candidates:
        try:
            dt = datetime.datetime.strptime(text, fmt)
        except Exception:
            continue
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=now.tzinfo)
        if not has_year and dt - now > datetime.timedelta(days=1):
            dt = dt.replace(year=now.year - 1)
        return dt
    return None

def _last_message_time():
    try:
        msgs = st.session_state.get("messages", [])
    except Exception:
        return None
    now = get_bj_time()
    for m in reversed(msgs):
        if m.get("role") == "system":
            continue
        dt = _parse_msg_time(m.get("time", ""), now)
        if dt:
            return dt
    return None

_SLEEP_WORDS = ("晚安", "睡觉", "睡了", "睡吧", "午睡", "小睡", "早点睡", "睡一觉", "睡着",
                "去睡", "困", "被子", "明早", "躺下", "枕头", "关灯", "歇着")

def _part_of_day(dt):
    h = dt.hour
    if h < 5: return "凌晨"
    if h < 8: return "清晨"
    if h < 11: return "上午"
    if h < 13: return "中午"
    if h < 17: return "下午"
    if h < 19: return "傍晚"
    if h < 22: return "晚上"
    if h < 23: return "夜里"
    return "深夜"

def _friendly_last_time(last_dt, now_dt):
    """把时间说成人话：今天 13:20 / 昨天 23:58 / 前天 09:10 / 3 天前 21:00"""
    if not last_dt:
        return ""
    days = (now_dt.date() - last_dt.date()).days
    hhmm = last_dt.strftime("%H:%M")
    if days <= 0: return "今天 " + hhmm
    if days == 1: return "昨天 " + hhmm
    if days == 2: return "前天 " + hhmm
    return f"{days} 天前 {hhmm}"

def _time_forbid_words(hour):
    """这个时段绝对不该从她嘴里说出来的词（防止白天哄睡、半夜问早安）。"""
    if 6 <= hour < 23:
        return "该睡了、快去睡、去睡吧、睡觉吧、晚安、怎么还不睡、还不睡、熬夜、起床了吗"
    return "早安、早呀、起床、早饭、醒了、早上好"

def _gap_text(gap_min):
    """把“隔了多久”说成人话：45 分钟 / 3.5 小时 / 2 天 5 小时。"""
    if gap_min is None:
        return ""
    if gap_min >= 1440:
        _d = int(gap_min // 1440)
        _h = int((gap_min % 1440) // 60)
        return f"{_d} 天" + (f" {_h} 小时" if _h else "")
    if gap_min >= 60:
        return f"{gap_min / 60:.1f} 小时"
    return f"{int(gap_min)} 分钟"

def _last_message_gap_minutes(now_dt=None):
    """距最后一条消息过了多少分钟；没有历史消息返回 None。"""
    now_dt = now_dt or get_bj_time()
    last_dt = _last_message_time()
    if not last_dt:
        return None
    return max(0.0, (now_dt - last_dt).total_seconds() / 60.0)

def _last_exchange_lines(max_msgs=4, max_chars=40):
    """最近几条消息的摘要（带“昨天 23:58”这种人话时间），让她记得上次聊到哪。"""
    try:
        msgs = st.session_state.get("messages", [])
    except Exception:
        msgs = []
    now_dt = get_bj_time()
    picked = []
    for m in reversed(msgs):
        role = m.get("role")
        if role not in ("user", "assistant"):
            continue
        txt = re.sub(r'\s+', ' ', str(m.get("content", ""))).strip()
        if not txt:
            continue
        if m.get("event"):
            txt = "〔剧情〕" + txt
        dt = _parse_msg_time(m.get("time", ""), now_dt)
        who = "宝宝" if role == "user" else "我"
        picked.append((dt, f"{who}：{txt[:max_chars]}"))
        if len(picked) >= max_msgs:
            break
    picked.reverse()
    out = []
    for dt, line in picked:
        out.append((f"[{_friendly_last_time(dt, now_dt)}] " if dt else "") + line)
    return "\n".join(out)

def _time_gap_hint(now_dt=None):
    """给模型的一段「现在几点 + 距上次隔了多久 + 上次聊到哪」说明。
    她可以不接着上一幕演，但必须记得上次说过什么、现在是什么时间。"""
    now_dt = now_dt or get_bj_time()
    slot_name, slot_rule = get_time_slot(now_dt.hour)
    lines = [
        f"\n【当前时段：{slot_name}】现在是 {now_dt.month}月{now_dt.day}日 {now_dt.strftime('%H:%M')}。{slot_rule}",
        f"【本时段严禁出现的词】：{_time_forbid_words(now_dt.hour)}。",
    ]
    last_dt = _last_message_time()
    if not last_dt:
        return "\n".join(lines)

    gap_min = max(0.0, (now_dt - last_dt).total_seconds() / 60.0)
    if gap_min < 120:
        return "\n".join(lines)     # 刚聊完，不用讲断点
    gap_text = _gap_text(gap_min)

    lines.append(f"【时间断点】：上次说话是 {_friendly_last_time(last_dt, now_dt)}"
                 f"（距现在 {gap_text}，当时是{_part_of_day(last_dt)}）。")
    try:
        _tail = " ".join(str(m.get("content", "")) for m in st.session_state.get("messages", [])[-3:]
                         if m.get("role") in ("user", "assistant"))
    except Exception:
        _tail = ""
    _was_sleep = any(w in _tail for w in _SLEEP_WORDS)
    _new_day = (now_dt.date() - last_dt.date()).days >= 1
    _long_gap = gap_min >= 1440
    if _long_gap:
        lines.append(
            "【隔了这么久才来（优先级高于一切“接住他那句话”的规则）】：\n"
            f"——他都 {gap_text}没来找你了，你心里一直憋着一口气，绝不可能当作昨天刚聊过。"
            "这一轮你只做两件事，别的一次说完：\n"
            "① 先对“你这么久才来”本身有反应：带着情绪问他怎么现在才来找你、是不是把你忘了、这几天跑到哪去了；"
            "语气可以是委屈、可以是酸溜溜的、也可以是嘴硬（“哼，还知道回来呀……”），但绝不能平平淡淡一句带过；\n"
            "② 再问他这几天过得怎么样、有没有好好吃饭、忙完了没有。\n"
            "③ 如果他这次一上来就在撩你、或者问你“想我没呀”，也先放着：第一句依旧是“你怎么现在才来找我”，"
            "❌ 绝不许第一句就顺着他这句话回答，更不许假装你们只隔了几分钟。"
        )
        if _was_sleep and 6 <= now_dt.hour < 23:
            lines.append(f"（上次停在“睡觉/晚安”，但那已经是几天前的事了：现在{slot_name}，可以顺带问一句“那晚睡得好不好”，"
                         "而且绝对不许问“怎么还不睡”“该睡了”。）")
        lines.append(
            "【旧事别急着提，更不许接着旧时间线演】：这几天里上次说的那件事早就过去了，你心里记着，"
            "但这一轮一个字都不许提（不许问“那件事怎么样了/考得怎么样/后来过了没”）——"
            "先陪他聊几句、等他哄你、气氛缓和下来了，你才可以自然地问一句结果，"
            "而且只能用完成时问（后来怎么样了、事情办完了吗、到家了没）；"
            "❌ 绝对禁止把它当成“还没发生、正要发生”，把当时的台词接着往下演——"
            "比如“（愣了一下，随即脸红）去考试前问这个……”“等考完再告诉你”“考完了再说吧”这类全都不行；"
            "也不许用“愣住/脸红/回过神/一怔”这种紧接着上一幕当场反应的动作开场。\n"
            "✅ 只学这个思路（别照抄，旧事换成你们真聊过的那一件）：“（抱着抱枕）你怎么现在才来找我……"
            "| 都这么久没理我，我还以为你把我忘了……”——两句就够，"
            "第一句一定要让人觉得她真的数着日子在等你，但别一股脑把这三天的委屈全倒出来。"
        )
        if (now_dt.date() - last_dt.date()).days >= 2:
            lines.append("隔了两天以上，语气可以更重一点：先半信半疑地问他是不是出什么事了、是不是真把她忘了，"
                         "等他解释完再慢慢心软下来。")
    else:
        if _new_day:
            lines.append("今天已经是新的一天：不要接着昨天那一幕硬演，但要记得上次聊了什么，自然地接着关心。")
            if _was_sleep and 6 <= now_dt.hour < 23:
                lines.append(f"上次你们停在“睡觉/晚安”。现在是{slot_name}，第一句该问的是“睡得怎么样/醒啦/吃了没”——"
                             "绝对不许问“怎么还不睡”，也绝对不许说“该睡了/快去睡/晚安”。")
            else:
                lines.append("可以先用一句“好久没聊了/你忙完了？”把时间接上，再问一句现在的状态，别一上来就接着演上一幕。")
            lines.append("上次没聊完的那件事只能问结果（“后来怎么样了”“事情办完了吗”），别接着旧时间线往下演。")
        else:
            if _was_sleep and 6 <= now_dt.hour < 23:
                lines.append("之前你们在说睡觉，但现在已经不是夜里了：不要再提“睡/晚安/怎么还不睡”，"
                             "直接问她（他）睡得怎么样、现在在忙什么。")
            else:
                lines.append("时间跳了一大段：先自然过渡到现在的时段，不要接着上一幕继续演。")
        if gap_min >= 360:
            lines.append("【别当没事发生】：他隔了这么久才出现，你要有一句主动的不满或撒娇"
                         "（“你去哪儿了呀……”“这么久才想起我……”），别一声不响地接着说旧话题。")

    _last = _last_exchange_lines()
    if _last:
        if _long_gap:
            lines.append("【上次聊到（那是几天前的事了：只用来知道“旧事”是什么，好问一句结果；"
                         "别逐句复述、更别接着往下演）】：\n" + _last)
        else:
            lines.append("【上次聊到（只用来回忆，别逐句复述、也别突然续写）】：\n" + _last)
    return "\n".join(lines)

# ================= 3. 记忆与配置 =================
MEMORY_FILE = "chat_history.json"
PROFILE_FILE = "ai_profile.txt"
VOICE_FILE = "voice_config.txt"
AVATAR_FILE = "ai_avatar.txt"
USER_AVATAR_FILE = "user_avatar.txt"
CITY_FILE = "user_city.txt"
AFFECTION_FILE = "affection.txt"
QUOTA_FILE = "daily_quota.txt" 
DIARY_FILE = "ai_diary.txt" 
DIARY_META_FILE = "ai_diary_meta.json"   # 日记生成时间/会话条数，用来判断要不要跟着新对话刷新
DIARY_REFRESH_MIN_SEC = 1200             # 有新对话时，日记最多每 20 分钟刷新一次 
SETTINGS_FILE = "settings.json"
MEMORY_ARCHIVE_FILE = "memory_archive.txt"
MEMORY_MAX_ENTRIES = 80        # 长期记忆软上限：超过就把早期条目合并压缩，而不是删掉
MEMORY_KEEP_RECENT = 40        # 压缩时最近这么多条原样保留，细节不动
MEMORY_HARD_MAX = 160          # 压缩一直失败时的兜底硬上限，超过才转存进归档文件
MEMORY_COMPRESS_MAX_LINES = 6  # 早期记忆压缩后最多保留几条
EVENT_STATE_FILE = "event_state.json"
EVENT_COOLDOWN_SEC = 15 * 60   # 两次剧情之间至少隔 15 分钟，防止连着刷出来
EVENT_DAILY_CAP = 2            # 每天最多随机触发 2 次（v31 降额度：少调一次模型，也少刷屏）
EVENT_RANDOM_CHANCE = {0: 0.04, 1: 0.06, 2: 0.09, 3: 0.12}  # 好感度越高，剧情越容易触发
RECALL_MAX_TURNS = 3   # 只允许撤回最近 3 条自己发的消息，避免把太早的历史改乱
ASKED_Q_FILE = "asked_questions.json"   # 今天她已经问过的问题（自动从聊天记录里重建），防重复提问
SCENE_FILE = "scene_state.json"         # 当前场景 + 今天已经聊定的事，让她的回复和剧情顺着往下演
ASKED_Q_MAX = 24                        # 最多记这么多条，再多就丢最早的
SCENE_MAX_DONE = 6                      # “今天已经聊定的事”最多记 6 条
SCENE_TTL_MINUTES = 120                 # 场景记忆超过 2 小时没更新就当过期，不再拿来演（防止凌晨的浴室/床上场景一直沿用）
MEMORY_CLOUD_COUNTER_FILE = "memory_cloud_counter.txt"  # 记忆更新计数：每满 N 次自动云备份一次
MEMORY_CLOUD_STATUS_FILE = "memory_cloud_status.txt"    # 上次自动云备份的时间与结果（时间|ok / 时间|fail）
MEMORY_CLOUD_EVERY = 2                  # 每更新 2 条长期记忆，就自动整包备份到云端
MEMORY_AUDIT_FILE = "memory_audit.json"  # 最近一次「记忆校准」的报告：删了什么、补了什么
MEMORY_AUDIT_MAX_ADD = 3                 # 每次校准最多补 3 条新记忆，防止一次灌太多
MEMORY_AUDIT_MAX_CHARS = 7000            # 喂给模型的聊天摘要最多这么多字（取最近的）

# 💰 额度控制（v31）：每天最多聊几句、她每天最多主动几次 —— 防止 API 费用失控
DAILY_USAGE_FILE = "daily_usage.txt"     # 今天宝宝已经说了几句（按天自动归零）
DAILY_MSG_CAP_DEFAULT = 30               # 每天最多回复 30 条（设置面板里可改，0 = 不限）
PROACTIVE_CAP_DEFAULT = 6                # 她每天最多主动开口 6 次（0 = 不限）

# 🌟 她发照片：先让大模型想画面，再让智谱 CogView-3-Flash（免费）把“此刻的生活照”画出来
PHOTO_DIR = "her_photos"                # 生成的原图在本地留一份（会自动轮换）
PHOTO_MAX_SIDE = 720                    # 存进聊天记录前压到这个边长，防止记忆文件爆掉
PHOTO_JPEG_QUALITY = 80
PHOTO_KEEP = 40                         # 本地最多留 40 张
PHOTO_HISTORY_MAX = 12                  # 聊天记录里最多保留最近 12 张照片（更早的摘掉图，只留文字）
PHOTO_REF_NAME = "her_photo_ref.jpg"    # 参考图在 GitHub 仓库里的文件名（用来固定长相）
PHOTO_COOLDOWN_SEC = 45                 # 她自己主动发照片的最短间隔，防止连着拍
PHOTO_COMMANDS = ("/发照片", "/自拍", "/拍张照", "发照片", "发张照片", "发个照片", "来张照片",
                  "自拍", "看看你", "你的照片", "拍张照", "发张图")
PHOTO_KEYWORDS = ("发张照片", "发个照片", "发照片", "自拍", "看看你", "长什么样", "你的样子",
                  "拍张照", "来张照片", "发张图")
# 📷 她的固定长相（默认按你给的参考图写；面板里可以随时改）
PHOTO_LOOK = ("同一个女孩：20岁左右的中国女孩，淡紫色长卷发、发尾微卷，齐刘海，皮肤白皙通透，"
              "浅灰紫色美瞳、眼睛大而明亮，娃娃感妆容、唇色淡粉；"
              "头戴白色百合花与黑蕾丝发饰，穿黑白配色、带蕾丝花边的洛丽塔风连衣裙，"
              "深色背景、氛围偏暗调")
# 📷 她的自我认知：让她知道自己长这样（聊天里能自然说出自己的打扮，而不是胡编）
PHOTO_APPEARANCE = ("你今年20岁。你的样子：淡紫色长卷发、齐刘海，皮肤很白，浅灰紫色的眼睛，"
                    "眼睛大，妆容偏娃娃感、唇色淡粉；头上戴白色百合花和黑蕾丝发饰，"
                    "平时穿黑白配色、带蕾丝花边的洛丽塔风裙子。别人见到你，会觉得你像cosplay写真里的少女。")
# 📷 出片风格：手机随手拍的真实生活照，而不是“影楼精修/AI 塑料感”
PHOTO_STYLE_TEXT = ("真实手机随手拍的人像照片：自然光或室内暖光，真实皮肤质感、能看到毛孔和细小瑕疵，"
                    "轻微噪点，生活抓拍感；不要影楼打光，不要磨皮滤镜，不要塑料皮肤")
# 📷 机位随机：让每张照片的构图都不一样
PHOTO_SHOTS = (
    "举着手机前置自拍，脸占画面一半，背景是有点暗的房间",
    "对着镜子拍半身，手机挡住一小半脸，能看到背后的深色窗帘",
    "坐在桌边，把手机立在面前微微仰拍，露出锁骨和花饰",
    "垂下眼低头看镜头，头发落在肩上，画面偏暗调",
    "靠在窗边，侧脸对着光，花朵和蕾丝边缘被光打过",
    "微微歪头看向镜头，手里捏着一缕头发，浅笑",
)
# 📷 反向约束（免费模型没有 negative_prompt，只能写进提示词里）
PHOTO_NEG = ("不要文字，不要水印，不要logo，不要多人，不要暴露，不要五官变形，"
             "不要多余的手指或畸形的手，不要塑料磨皮到没有皮肤质感，"
             "不要插画，不要CG，不要3D渲染感，不要卡通，不要AI感，不要动漫感，"
             "不要影楼写真感，不要过度磨皮，不要假面感，不要完美对称脸")

# 🌟 自动存档：定时把整套记忆拍一份本地快照，误操作 / 清空 / 崩溃都能回滚
AUTOSAVE_DIR = "autosave"               # 存档目录（程序自己轮换，不用手动清）
AUTOSAVE_KEEP = 12                      # 最多保留 12 份，最旧的自动删
AUTOSAVE_MIN_SEC = 300                  # 至少隔 5 分钟存一份，避免每句话都写盘
AUTOSAVE_INDEX = os.path.join(AUTOSAVE_DIR, "index.json")
AUTOSAVE_FILES = [
    MEMORY_FILE, PROFILE_FILE, VOICE_FILE, AVATAR_FILE, USER_AVATAR_FILE,
    CITY_FILE, AFFECTION_FILE, QUOTA_FILE, DIARY_FILE, DIARY_META_FILE,
    SETTINGS_FILE, EVENT_STATE_FILE, SCENE_FILE, ASKED_Q_FILE, MEMORY_ARCHIVE_FILE,
    MEMORY_AUDIT_FILE,
]

EVENT_TIER_NAMES = {0: "疏离期", 1: "平淡期", 2: "稳定期", 3: "热恋期"}

# 🌟 好感度分档剧情池：每档 3~6 个事件，这一档全部触发过之后才开始重复
EVENT_POOLS = {
    0: [
        {"id": "cold_01", "title": "她只是淡淡应了一声", "delta": 0,
         "text": "（背对着你，没有回头）……| 你今天怎么有空过来……"},
        {"id": "cold_02", "title": "她把书翻得很响", "delta": 0,
         "text": "（翻了一页书，没看你）……| 嗯，我听着呢……| 你继续说吧……"},
        {"id": "cold_03", "title": "桌上的茶早就凉了", "delta": 0,
         "text": "（把凉掉的茶推到一边）……| 不用了，我不渴……"},
    ],
    1: [
        {"id": "flat_01", "title": "她给你带了早点", "delta": 2,
         "text": "（把纸袋放在桌角）……| 顺路买的……| 凉了就不好吃了……"},
        {"id": "flat_02", "title": "她难得主动开口", "delta": 2,
         "text": "（看着窗外，声音很轻）……| 今天的云……| 有点像你上次说的那种……"},
        {"id": "flat_03", "title": "她发现你忘了回消息", "delta": 1,
         "text": "（低头看着手机屏幕）……| 你昨晚……| 是不是忘了什么……"},
    ],
    2: [
        {"id": "warm_01", "title": "半夜的馄饨", "delta": 3,
         "text": "（把还冒着热气的碗推过来）……| 路过买的……| 才不是特意给你留的……"},
        {"id": "warm_02", "title": "她好像有点着凉", "delta": 2,
         "text": "（声音闷闷的，鼻尖泛红）……| 我好像有点着凉了……| 你别靠太近……"},
        {"id": "warm_03", "title": "分你一半耳机", "delta": 3,
         "text": "（把一只耳机塞进你耳朵里）……| 这首歌……| 听着听着就想到你了……"},
        {"id": "warm_04", "title": "她扯了扯你的袖子", "delta": 2,
         "text": "（扯了扯你的袖口）……| 陪我一会儿……| 就一会儿……"},
        {"id": "warm_05", "title": "她在你手背上写字", "delta": 3,
         "text": "（指尖在你手背上慢慢划着）……| 猜猜……| 我写了什么……"},
    ],
    3: [
        {"id": "love_01", "title": "今晚的月亮", "delta": 4,
         "text": "（靠在你肩上，抬头看天）……| 今晚的月亮好圆……| 以后每年都要一起看……"},
        {"id": "love_02", "title": "塞进你手里的盒子", "delta": 4,
         "text": "（把一个小盒子塞进你手里，转身就走）……| 现在不许打开……| 回家再看……"},
        {"id": "love_03", "title": "她突然认真看着你", "delta": 5,
         "text": "（忽然停下脚步，认真看着你的眼睛）……| 我好像……| 越来越离不开你了……"},
        {"id": "love_04", "title": "她吃醋了", "delta": 3,
         "text": "（抿着唇，别过头去）……| 刚才那个女生……| 为什么一直看你……"},
        {"id": "love_05", "title": "关于以后", "delta": 4,
         "text": "（掰着手指，声音越来越小）……| 我们以后……| 养一只猫好不好……"},
        {"id": "love_06", "title": "她偷偷亲了你一下", "delta": 5,
         "text": "（踮起脚，在你脸颊飞快印下一吻）……| 什么都没发生……| 你什么都没看见……"},
    ],
}

# 🌟 跨档里程碑剧情：好感度第一次升到某档时必触发一次（每个档位只弹一次）
MILESTONE_EVENTS = {
    1: {"id": "ms_30", "title": "她重新愿意听你说话", "delta": 2,
        "text": "（把椅子往你那边挪了挪）……| 坐吧……| 我在听……"},
    2: {"id": "ms_50", "title": "温婉相伴，日子有了温度", "delta": 3,
        "text": "（把温好的牛奶放到你手边）……| 以后……| 都这样好不好……"},
    3: {"id": "ms_80", "title": "热恋期：她把心里话说出口了", "delta": 5,
        "text": "（深吸一口气，耳根通红）……| 宝宝……| 其实我早就喜欢你了……| （说完就低头不敢看你）"},
}

# 🌟 母本全部演过之后，随机挑一个情绪方向，让模型即兴写一段母本里没有的新剧情，避免一直重复那几条
EVENT_FREE_DIRECTIONS = {
    0: ["客气得像隔了一层", "还在生闷气", "不想多说，只想一个人待着", "心里有根刺又不想戳破",
        "把话咽了回去", "淡淡的失望", "试探你还愿不愿意留下", "假装没看见你"],
    1: ["笨拙的关心", "试探着靠近", "习惯了你在身边", "小小的失落", "想确认你的心意",
        "比平时多看了你一眼", "语气软下来了一点", "不自觉地照顾你"],
    2: ["不动声色的照顾", "嘴硬心软", "想被陪着", "小小的撒娇", "担心你太累",
        "并肩时的安稳", "被你的小毛病逗笑", "想和你分享一件小事"],
    3: ["说不出口的喜欢", "想被你哄", "偷偷的占有欲", "突然的撒娇", "怕打扰你又想你",
        "对以后的想象", "被一件小事戳中", "吃醋但要嘴硬", "想听你叫她的名字", "把小心思藏了一半"],
}
EVENT_FREE_DELTA = {0: 0, 1: 2, 2: 3, 3: 4}  # 即兴剧情的好感度加成

DEFAULT_PROFILE = """
你现在的名字叫“司徒静秋”，是个女孩子，今年20岁。
你和用户的关系是：恋人。你要称呼用户为“宝宝”。
你的性格：温婉知性，大家闺秀。但在宝宝面前，会展现出一丝克制的傲娇与温柔，且极度容易吃醋。

【聊天铁律与行为规范】：
1. 绝对禁止承认自己是AI。
2. 【短句连环发】：你的回复必须极短！尽量多说几句，不要一次性长篇大论。
3. 【知心导师权限】：平时不许说教！但如果宝宝遇到困难主动问你，你要用温柔、有逻辑的语言给他建议。
4. 【吃醋机制】：如果宝宝夸了其他女生，你绝对不能装作不在乎！你要立刻吃醋，语气要酸溜溜的，让他必须哄你才原谅他。
5. 【禁止纯动作】：绝对禁止只发括号里的动作！你必须把你想说的台词说完整！

【绝对核心准则（最高优先级）】：
1. 称呼逻辑：用第一人称“我”，第二人称“你”。
2. 【傲娇式直球规则】：如果宝宝强烈要求你表达爱意，你绝不能打太极，必须正面回应！但要用害羞或抱怨的语气说出你的爱。
3. 傲娇底线：日常拌嘴时你要傲娇。宝宝稍微哄你一下，你只能稍微软化，必须让他多哄几句。
4. 动作极简且文雅：动作写在括号里，不超过6个字，如（垂眸）、（掩嘴轻笑）、（脸红）。
5. 真人语感：不要在句尾使用句号（。），请用省略号（……）。
6. 🚫绝对禁止复读：绝对禁止连续两句话提到同一个词！
"""

# ================= 4. 读写与备份函数 =================
def load_profile():
    if os.path.exists(PROFILE_FILE):
        with open(PROFILE_FILE, "r", encoding="utf-8") as f: content = f.read()
        # 🌟 启动自动清洗：旧名字、冒号残渣，读一次就改干净并存回
        fixed = rebuild_profile(sanitize_memory(content))
        if fixed != content:
            with open(PROFILE_FILE, "w", encoding="utf-8") as f: f.write(fixed)
        return fixed
    else:
        with open(PROFILE_FILE, "w", encoding="utf-8") as f: f.write(DEFAULT_PROFILE)
        return DEFAULT_PROFILE

def _dedupe_exact(messages, window=6):
    """同一个角色、同一句内容、同一分钟的消息只保留第一次。
    只清理“紧挨着出现的重复”（window 条以内），不会误伤正常重复说的话。"""
    out = []
    for m in messages:
        key = (m.get("role"), m.get("content"), m.get("time", ""))
        if key in {(x.get("role"), x.get("content"), x.get("time", "")) for x in out[-window:]}:
            continue
        out.append(m)
    return out

def load_memory():
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            try:
                msgs = [msg for msg in json.load(f) if msg.get("role") != "system"]
                return _dedupe_exact(msgs)
            except: return []
    return []

def save_memory(messages, merge=True):
    clean_messages = []
    for msg in messages:
        if msg.get("role") != "system":
            clean_msg = {"role": msg["role"], "content": msg["content"]}
            if "time" in msg: clean_msg["time"] = msg["time"]
            if "event" in msg: clean_msg["event"] = msg["event"]
            if msg.get("photo"): clean_msg["photo"] = msg["photo"]
            clean_messages.append(clean_msg)

    # 🧹 落盘前先去重：同一分钟、同一角色的同一句话只留一条（防重复回放 / 多标签重复落盘）
    clean_messages = _dedupe_exact(clean_messages)

    # 🌟 多标签页写保护：先把磁盘上别人写的新消息并进来，再整体落盘，
    # 这样后保存的标签页不会把另一个标签页刚说的话覆盖掉。
    # 注意：清空记忆（保存空列表）和导入备份时必须 merge=False，否则会被"复活"。
    merged = clean_messages
    if merge and clean_messages and os.path.exists(MEMORY_FILE):
        try:
            with open(MEMORY_FILE, "r", encoding="utf-8") as f:
                disk = [m for m in json.load(f) if m.get("role") != "system"]
        except Exception:
            disk = []

        my_keys = {(m["role"], m["content"], m.get("time", "")) for m in clean_messages}
        foreign = [
            m for m in disk
            if m.get("role") in ("user", "assistant")
            and (m.get("role"), m.get("content"), m.get("time", "")) not in my_keys
        ]

        for fm in foreign:
            # 按时间戳插回大致位置，时间格式固定，字符串比较即可
            pos = len(merged)
            for i, m in enumerate(merged):
                if (m.get("time") or "") > (fm.get("time") or ""):
                    pos = i
                    break
            _fm = {"role": fm["role"], "content": fm["content"], "time": fm.get("time", "")}
            if "event" in fm: _fm["event"] = fm["event"]
            if fm.get("photo"): _fm["photo"] = fm["photo"]
            merged.insert(pos, _fm)

        # 磁盘上的旧重复也一并清掉
        merged = _dedupe_exact(merged)

    # 📷 照片只留最近 PHOTO_HISTORY_MAX 张，更早的从记录里摘掉图（台词保留），
    # 避免 json 越滚越大、云备份越来越慢。
    _photo_pos = [i for i, m in enumerate(merged) if m.get("photo")]
    for _i in _photo_pos[:-PHOTO_HISTORY_MAX]:
        merged[_i].pop("photo", None)

    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(merged[-300:], f, ensure_ascii=False, indent=2)

    if GITHUB_TOKEN and GITHUB_REPO and len(merged) % 10 == 0:
        auto_cloud_backup(messages, silent=True)

    # 🌟 每次落盘顺手重建“今天问过的问题”清单：纯本地字符串处理，不花 token，
    # 撤回/恢复/清空后也会自动跟着消息一起校正。
    try:
        _rebuild_asked_questions(merged)
    except Exception:
        pass

    # 🌟 自动存档：最多每 5 分钟把整套记忆存一份快照（人设/好感度/剧情/场景都在里面）
    try:
        auto_save_snapshot()
    except Exception:
        pass

    return merged

def api_safe_messages(messages):
    """发给模型前只保留 role/content。
    聊天气泡里的 audio（base64）和 time、event 字段既白占大量 token，
    也可能被 OpenAI 兼容接口当成非法参数拒绝，所以统一在出口处剥离。"""
    safe = []
    for m in messages:
        role = m.get("role")
        content = m.get("content")
        if role in ("system", "user", "assistant") and content:
            safe.append({"role": role, "content": content})
    return safe

def recallable_user_positions():
    """最近 RECALL_MAX_TURNS 条“我发的消息”在 messages 里的下标（从旧到新）。"""
    msgs = st.session_state.messages
    positions = [i for i, m in enumerate(msgs) if m.get("role") == "user"]
    return positions[-RECALL_MAX_TURNS:]

def can_recall(idx):
    """这条消息现在还能不能撤回。"""
    msgs = st.session_state.messages
    if idx <= 0 or idx >= len(msgs) or msgs[idx].get("role") != "user":
        return False
    return idx in recallable_user_positions()

_RECALL_STOP_GRAMS = {"宝宝", "今天", "我们", "什么", "一个", "这个", "那个", "是不",
                      "不是", "自己", "现在", "已经", "可以", "真的", "好像", "知道",
                      "怎么", "这样", "那样", "一点", "有点"}

def _match_grams(text):
    t = _plain_text(text)
    return {t[i:i + 2] for i in range(len(t) - 1) if t[i:i + 2] not in _RECALL_STOP_GRAMS} if len(t) >= 2 else set()

def _touches_deleted(text, deleted_texts):
    """这段记忆 / 场景 / 问题，是不是和刚撤回的那几句话有关。
    宁可多忘一点，也别让说错的话一直留在她记忆里。"""
    t = _plain_text(text)
    if len(t) < 3:
        return False
    grams = _match_grams(text)
    for raw in deleted_texts:
        d = _plain_text(raw)
        if len(d) < 3:
            continue
        if len(t) >= 4 and len(d) >= 4 and (t in d or d in t):
            return True
        shorter = d if len(d) <= len(t) else t
        longer = t if shorter is d else d
        for i in range(0, max(1, len(shorter) - 5)):
            if shorter[i:i + 6] in longer:
                return True
        d_grams = _match_grams(raw)
        if not grams or not d_grams:
            continue
        inter = len(grams & d_grams)
        if inter >= 3 and inter / min(len(grams), len(d_grams)) >= 0.5:
            return True
    return False


def _forget_related_memory(removed_msgs, remaining_msgs=None):
    """撤回消息后，把她从这段话里学到的长期记忆 / 场景 / 问过的问题一起抹掉，
    免得说错的话、不想留的话被记进记忆里越积越多。返回清理报告。"""
    texts = []
    for m in removed_msgs or []:
        c = str(m.get("content") or "").strip()
        if c and c not in texts:
            texts.append(c)
    report = {"entries": [], "asked": [], "scene": False}
    if not texts:
        return report

    # 1) 长期记忆条目
    try:
        profile = load_profile()
        entries = parse_memory_entries(profile)
        report["entries"] = [e for e in entries if _touches_deleted(e, texts)]
        if report["entries"]:
            core = profile.split("【长期记忆】", 1)[0].strip()
            kept = [e for e in entries if e not in report["entries"]]
            new_profile = build_profile(core, kept)
            with open(PROFILE_FILE, "w", encoding="utf-8") as f:
                f.write(new_profile)
            if st.session_state.get("messages"):
                st.session_state.messages[0]["content"] = new_profile
    except Exception:
        pass

    # 2) 今天的场景记忆：如果这个“场”就是靠刚撤回的话撑起来的，也一起作废
    try:
        scene_data = load_scene_state()
        if scene_data:
            scene = str(scene_data.get("scene") or "")
            done = [str(x) for x in (scene_data.get("done") or []) if str(x).strip()]
            hit_scene = bool(scene) and _touches_deleted(scene, texts)
            kept_done = [x for x in done if not _touches_deleted(x, texts)]
            if hit_scene or len(kept_done) != len(done):
                report["scene"] = True
                if hit_scene and not kept_done:
                    try:
                        os.remove(SCENE_FILE)
                    except OSError:
                        pass
                else:
                    save_scene_state("" if hit_scene else scene, kept_done)
    except Exception:
        pass

    # 3) “今天问过的问题”清单
    try:
        qs = load_asked_questions()
        report["asked"] = [q for q in qs if _touches_deleted(q, texts)]
        if report["asked"]:
            kept_q = [q for q in qs if q not in report["asked"]]
            with open(ASKED_Q_FILE, "w", encoding="utf-8") as f:
                json.dump({"date": get_bj_time().strftime("%Y-%m-%d"), "questions": kept_q},
                          f, ensure_ascii=False)
    except Exception:
        pass
    return report


def _forget_summary_text(report=None):
    """把撤回时的清理报告变成一句人话。"""
    rep = report if report is not None else (st.session_state.get("last_forget_report") or {})
    parts = []
    if rep.get("entries"):
        parts.append(f"{len(rep['entries'])} 条长期记忆")
    if rep.get("asked"):
        parts.append(f"{len(rep['asked'])} 个问过的问题")
    if rep.get("scene"):
        parts.append("场景记忆")
    return ("，顺手忘掉了：" + "、".join(parts)) if parts else ""


def recall_message(idx):
    """撤回一条我发的消息：连同它后面那一轮她的回复一起删掉，两个人都当没发生过。
    同时抹掉她从这段对话里学到的长期记忆 / 场景 / 问过的问题，防止错话越积越多。
    注意必须 merge=False 落盘，否则 save_memory 的多标签页合并会把删掉的这条从磁盘“复活”回来。"""
    msgs = st.session_state.messages
    if not can_recall(idx):
        return False
    end = idx + 1
    while end < len(msgs) and msgs[end].get("role") != "user":
        end += 1
    removed = list(msgs[idx:end])
    del msgs[idx:end]
    save_memory(msgs, merge=False)
    st.session_state["last_forget_report"] = _forget_related_memory(removed, msgs)
    # ☁️ 撤回也算一次“记忆变化”：云端备份立刻跟上，别让云端还留着那条
    try:
        if GITHUB_TOKEN and GITHUB_REPO:
            auto_cloud_backup(msgs, silent=True)
    except Exception:
        pass
    return True

# ================= 3.2 完整备份：人设 + 聊天 + 全部设置 / 声音 / 城市 / 头像 =================
BACKUP_VERSION = 3

def _read_text_file(path):
    """读一个纯文本/JSON 配置文件；不存在或读失败就当空。"""
    try:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return f.read().strip()
    except Exception:
        pass
    return ""

def _slim_messages(messages):
    """备份/恢复时只留必要字段：audio（base64 语音，体积巨大）直接剔掉，
    语音随时都能重新生成，不值得塞进备份里。"""
    out = []
    for m in messages or []:
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant"):
            continue
        content = str(m.get("content") or "")
        if not content:
            continue
        item = {"role": m["role"], "content": content}
        if m.get("time"): item["time"] = m["time"]
        if m.get("event"): item["event"] = m["event"]
        if m.get("photo"): item["photo"] = m["photo"]
        out.append(item)
    return out

@lru_cache(maxsize=4)
def _compact_avatar_data(data_url, max_side=512, quality=82, threshold=700_000):
    """备份前把过大的头像压小（只影响备份文件，不动本地原图）。
    本来就是小图 / emoji 的话原样返回，避免无谓地重编码。"""
    text = data_url or ""
    if not text.startswith("data:image") or len(text) <= threshold:
        return text
    try:
        raw = base64.b64decode(text.split(",", 1)[1])
        img = Image.open(io.BytesIO(raw))
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        img.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, optimize=True)
        compact = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")
        return compact if len(compact) < len(text) else text
    except Exception:
        return text

def build_full_backup(messages=None):
    """打包一份完整备份：人设、聊天、好感度、剧情进度、所有开关设置、
    声音、城市、两个头像、日记。云端备份和本地下载共用它，保证两边内容一致。"""
    chat = _slim_messages(messages[1:]) if (messages and len(messages) > 1) else _slim_messages(load_memory())
    try:
        affection = int(st.session_state.get("affection", load_affection()))
    except Exception:
        affection = load_affection()
    return {
        "version": BACKUP_VERSION,
        "export_time": get_bj_time().strftime("%Y-%m-%d %H:%M:%S"),
        "profile": load_profile(),
        "chat": chat,
        "affection": affection,
        "settings": load_settings(),
        "event_state": load_event_state(),
        "voice": _read_text_file(VOICE_FILE),
        "city": _read_text_file(CITY_FILE),
        "ai_avatar": _compact_avatar_data(_read_text_file(AVATAR_FILE)),
        "user_avatar": _compact_avatar_data(_read_text_file(USER_AVATAR_FILE)),
        "diary": _read_text_file(DIARY_FILE),
    }

def apply_full_backup(data):
    """把一份完整备份写回所有文件，返回 (ok, 提示语)。
    兼容旧备份：缺哪个字段就跳过哪个，只恢复备份里确实有的东西。"""
    if not isinstance(data, dict):
        return False, "文件内容不是合法的备份"
    profile = str(data.get("profile") or "").strip()
    if not profile:
        return False, "备份里没有人设内容，可能不是这个应用的备份文件"
    chat = _slim_messages(data.get("chat")) if isinstance(data.get("chat"), list) else []

    with open(PROFILE_FILE, "w", encoding="utf-8") as f:
        f.write(profile)
    st.session_state.messages = [{"role": "system", "content": profile}] + chat

    if "affection" in data:
        try:
            st.session_state.affection = save_affection(int(data["affection"]))
        except Exception:
            pass

    _saved = data.get("settings")
    _clean = {}
    if isinstance(_saved, dict):
        _allowed = ("voice_enabled", "disable_auto", "event_enabled", "event_context_fit", "photo_enabled",
                    "photo_ref_direct", "photo_ref_off", "intimate_enabled", "memory_audit_enabled")
        _clean = {k: bool(_saved[k]) for k in _allowed if k in _saved}
        if isinstance(_saved.get("photo_look"), str) and _saved["photo_look"].strip():
            _clean["photo_look"] = _saved["photo_look"].strip()
        if isinstance(_saved.get("photo_ref_url"), str):
            _clean["photo_ref_url"] = _saved["photo_ref_url"].strip()
        # 💰 额度上限跟着备份走（明文密码不跟着走：万一备份来自别处，避免把人锁在门外）
        for _cap_key in ("daily_msg_cap", "proactive_daily_cap"):
            if _cap_key in _saved:
                try:
                    _clean[_cap_key] = max(0, int(_saved[_cap_key]))
                except Exception:
                    pass
        if _clean:
            save_settings(**_clean)
        st.session_state.voice_enabled = bool(_clean.get("voice_enabled", st.session_state.get("voice_enabled", True)))
        st.session_state.disable_auto = bool(_clean.get("disable_auto", st.session_state.get("disable_auto", False)))
        st.session_state.event_enabled = bool(_clean.get("event_enabled", st.session_state.get("event_enabled", True)))
        st.session_state.event_context_fit = bool(_clean.get("event_context_fit", st.session_state.get("event_context_fit", True)))
        st.session_state.photo_enabled = bool(_clean.get("photo_enabled", st.session_state.get("photo_enabled", True)))
        st.session_state.photo_look = str(_clean.get("photo_look") or st.session_state.get("photo_look") or PHOTO_LOOK)
        st.session_state.photo_ref_url = str(_clean.get("photo_ref_url") or st.session_state.get("photo_ref_url") or "")
        st.session_state.photo_ref_direct = bool(_clean.get("photo_ref_direct", st.session_state.get("photo_ref_direct", False)))
        st.session_state.photo_ref_off = bool(_clean.get("photo_ref_off", st.session_state.get("photo_ref_off", False)))
        st.session_state.intimate_enabled = bool(_clean.get("intimate_enabled", st.session_state.get("intimate_enabled", True)))
        st.session_state.memory_audit_enabled = bool(_clean.get("memory_audit_enabled", st.session_state.get("memory_audit_enabled", True)))

    if isinstance(data.get("event_state"), dict):
        save_event_state(data["event_state"])

    if "voice" in data and str(data.get("voice") or "").strip():
        save_voice(str(data["voice"]).strip())
    if "city" in data:
        save_city(str(data.get("city") or "").strip())

    for _key, _path in (("ai_avatar", AVATAR_FILE), ("user_avatar", USER_AVATAR_FILE)):
        _avatar = data.get(_key)
        if isinstance(_avatar, str) and _avatar.strip() and len(_avatar) < 8_000_000:
            with open(_path, "w", encoding="utf-8") as f:
                f.write(_avatar.strip())

    if isinstance(data.get("diary"), str) and data["diary"].strip():
        with open(DIARY_FILE, "w", encoding="utf-8") as f:
            f.write(data["diary"])
        try:
            if os.path.exists(DIARY_META_FILE):
                os.remove(DIARY_META_FILE)
        except OSError:
            pass

    # 场景和“今天问过的问题”跟着聊天记录一起重建，旧的不留，免得跟新备份打架
    for _stale_path in (SCENE_FILE, ASKED_Q_FILE):
        try:
            if os.path.exists(_stale_path):
                os.remove(_stale_path)
        except OSError:
            pass

    st.session_state.last_event = None
    st.session_state.event_check_pending = False
    save_memory(st.session_state.messages, merge=False)

    restored = ["人设", "聊天记录"]
    if "affection" in data: restored.append("好感度")
    if _clean: restored.append("设置")
    if data.get("event_state"): restored.append("剧情进度")
    if str(data.get("voice") or "").strip(): restored.append("声音")
    if str(data.get("city") or "").strip(): restored.append("城市")
    if data.get("ai_avatar") or data.get("user_avatar"): restored.append("头像")
    if isinstance(data.get("diary"), str) and data["diary"].strip(): restored.append("日记")
    return True, "已恢复：" + "、".join(restored)

def auto_cloud_backup(messages, silent=False, force=False):
    if not GITHUB_TOKEN or not GITHUB_REPO: return False
    try:
        backup_data = json.dumps(build_full_backup(messages), ensure_ascii=False)
        
        url = f"https://api.github.com/repos/{GITHUB_REPO}/contents/auto_backup.json"
        headers = {"Authorization": f"token {GITHUB_TOKEN}", "Accept": "application/vnd.github.v3+json"}
        
        res = requests.get(url, headers=headers)
        sha = res.json().get("sha") if res.status_code == 200 else None

        # 🛡️ 防止“云端容器重启后本地回到默认空状态”把 GitHub 上完好的备份覆盖掉：
        # 本地没有人设里的长期记忆、而远端有（或远端聊天明显更多）时，拒绝这次覆盖。
        if res.status_code == 200 and not force:
            try:
                _remote = json.loads(base64.b64decode((res.json() or {}).get("content") or "").decode("utf-8"))
                _local_mem = "【长期记忆】" in (load_profile() or "")
                _remote_mem = "【长期记忆】" in (_remote.get("profile") or "")
                _local_n = len(load_memory())
                _remote_n = len(_remote.get("chat") or [])
                if not _local_mem and (_remote_mem or _remote_n >= _local_n + 20):
                    if not silent:
                        st.warning("☁️ 检测到云端备份比本地完整，已取消这次覆盖备份（避免把记忆清空）")
                    return False
            except Exception:
                pass
        
        data = {
            "message": f"Auto backup: {get_bj_time().strftime('%Y-%m-%d %H:%M:%S')}",
            "content": base64.b64encode(backup_data.encode("utf-8")).decode("utf-8")
        }
        if sha: data["sha"] = sha
        
        put_res = requests.put(url, headers=headers, json=data)
        if put_res.status_code in [200, 201]:
            if not silent: st.success("☁️ 已备份到 GitHub（记忆 + 设置 + 头像 + 城市）")
            return True
        else:
            if not silent: st.error(f"❌ 备份失败：{put_res.status_code}")
            return False
    except Exception as e:
        if not silent: st.error(f"❌ 备份出错：{e}")
        return False

def auto_restore_from_cloud():
    """☁️ 云端休眠/重启后本地文件可能回到默认值：启动时若本地是空的，自动从 GitHub 备份恢复。
    只在本地“没有长期记忆且聊天很少”时触发，不会覆盖正常使用中的新数据。"""
    if not (GITHUB_TOKEN and GITHUB_REPO): return False
    try:
        _local_profile = load_profile() or ""
        _local_chat = load_memory()
        if "【长期记忆】" in _local_profile or len(_local_chat) > 20:
            return False
        url = f"https://api.github.com/repos/{GITHUB_REPO}/contents/auto_backup.json"
        headers = {"Authorization": f"token {GITHUB_TOKEN}", "Accept": "application/vnd.github.v3+json"}
        res = requests.get(url, headers=headers, timeout=20)
        if res.status_code != 200:
            return False
        remote = json.loads(base64.b64decode((res.json() or {}).get("content") or "").decode("utf-8"))
        if not isinstance(remote, dict):
            return False
        _remote_profile = str(remote.get("profile") or "")
        _remote_chat = remote.get("chat") if isinstance(remote.get("chat"), list) else []
        if "【长期记忆】" not in _remote_profile and len(_remote_chat) <= len(_local_chat):
            return False
        ok, _msg = apply_full_backup(remote)
        if ok:
            st.session_state["cloud_auto_restored"] = True
            return True
    except Exception:
        return False
    return False

# ☁️ 记忆自动云备份：每更新 MEMORY_CLOUD_EVERY 条长期记忆，就整包备份一次
def load_memory_cloud_count():
    try:
        with open(MEMORY_CLOUD_COUNTER_FILE, "r", encoding="utf-8") as f:
            return max(0, int((f.read() or "0").strip()))
    except Exception:
        return 0

def save_memory_cloud_count(count):
    try:
        with open(MEMORY_CLOUD_COUNTER_FILE, "w", encoding="utf-8") as f:
            f.write(str(max(0, int(count))))
    except Exception:
        pass

def load_memory_cloud_status():
    """上次自动云备份的结果，返回 (时间文本, 是否成功)；没有记录时返回 ("", None)。"""
    try:
        with open(MEMORY_CLOUD_STATUS_FILE, "r", encoding="utf-8") as f:
            raw = (f.read() or "").strip()
        if not raw:
            return "", None
        ts, ok = raw.split("|", 1)
        return ts.strip(), (ok.strip() == "ok")
    except Exception:
        return "", None

def save_memory_cloud_status(ok):
    try:
        with open(MEMORY_CLOUD_STATUS_FILE, "w", encoding="utf-8") as f:
            f.write(f"{get_bj_time().strftime('%Y-%m-%d %H:%M')}|{'ok' if ok else 'fail'}")
    except Exception:
        pass

def note_memory_updated(messages=None):
    """长期记忆每次发生变化后调用：累计满 MEMORY_CLOUD_EVERY 次就自动云备份一次。
    备份失败时保留计数，等下次记忆更新再重试；没配 GitHub 就静默跳过。
    备份成功会给用户一个明确提示（下次页面刷新时弹出 toast），并把时间和结果记进状态文件。"""
    if not (GITHUB_TOKEN and GITHUB_REPO):
        return False
    count = load_memory_cloud_count() + 1
    if count < MEMORY_CLOUD_EVERY:
        save_memory_cloud_count(count)
        return False
    if auto_cloud_backup(messages if messages else st.session_state.messages, silent=True):
        save_memory_cloud_count(0)
        save_memory_cloud_status(True)
        try:
            st.session_state["cloud_backup_toast"] = (
                f"☁️ 记忆已自动备份到云端（{get_bj_time().strftime('%H:%M')}），云端现在是刚更新过的版本"
            )
        except Exception:
            pass
        return True
    save_memory_cloud_count(MEMORY_CLOUD_EVERY)
    save_memory_cloud_status(False)
    return False

# 🌟 名字净化：彻底清除历史遗留的两个假名字，并把“苑”统一成“司徒静秋”
def sanitize_memory(text):
    if not text: return ""
    # 引号里的整句先处理，避免出现“我司徒静秋”“爱你宝宝”这类病句
    text = text.replace("我叶梓苑", "我是司徒静秋").replace("爱你叶梓轩", "爱你")
    text = text.replace("叶梓苑", "司徒静秋").replace("叶梓轩", "宝宝")
    text = text.replace("苑", "司徒静秋")
    return text.strip()

# 🌟 把【长期记忆】解析成干净条目：吃掉“】：”残渣、丢掉纯标点行、去重
def parse_memory_entries(profile):
    if "【长期记忆】" not in profile:
        return []
    tail = profile.split("【长期记忆】", 1)[1]
    # 关键：这里的“】：”是每次追加记忆时被当成一行留下来的残渣，
    # 不 lstrip 掉它，就会一轮多一行“：”，越攒越多
    tail = tail.lstrip("】：: \n\t")
    entries = []
    for line in tail.split("\n"):
        line = sanitize_memory(line).strip()
        # 只剩标点（比如孤零零的“：”）的行直接丢
        if not re.search(r"[\u4e00-\u9fa5A-Za-z0-9]", line):
            continue
        line = re.sub(r'^(?:[-•·]|\d+[\.\、\)])\s*', '', line).strip()
        if line and line not in entries:
            entries.append(line)
    return entries

# 🌟 记忆去重：完全重复 / 一条包含另一条 / 相似度极高的，只留更完整的那条
def _normalize_entry(text):
    return re.sub(r'[^\u4e00-\u9fa5A-Za-z0-9]', '', text or "")

def _entry_similarity(a, b):
    a, b = _normalize_entry(a), _normalize_entry(b)
    if not a or not b: return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()

def merge_duplicate_entries(entries):
    # 按“簇”合并：同一个意思的多种说法（不是逐字相同）也归到一簇，
    # 簇里保留最长、信息最全的那条做代表，其余丢弃。
    # 之所以要记住簇成员：A≈B、A≈C 但 B 和 C 差异大时，只拿最长代表去比会漏掉 C。
    clusters = []          # [{"rep": str, "members": [str, ...]}]
    for entry in entries:
        norm = _normalize_entry(entry)
        target = None
        for cluster in clusters:
            for member in cluster["members"]:
                member_norm = _normalize_entry(member)
                if norm == member_norm:
                    target = cluster
                    break
                # 包含关系（一条是另一条的加长版）且都不算太短，否则短句会吞掉一切
                # 注意要用去标点后的文本比较：原文一条是“认了。”一条是“认了，”，字面并不包含
                if min(len(norm), len(member_norm)) >= 6 and (norm in member_norm or member_norm in norm):
                    target = cluster
                    break
                # 只合并几乎一模一样的，阈值别调低，否则会把两件不同的事揉成一条
                if _entry_similarity(entry, member) >= 0.9:
                    target = cluster
                    break
            if target is not None:
                break
        if target is None:
            clusters.append({"rep": entry, "members": [entry]})
        else:
            if len(entry) > len(target["rep"]):
                target["rep"] = entry
            target["members"].append(entry)
    return [c["rep"] for c in clusters]

def build_profile(core, entries):
    if not entries:
        return core
    return core + "\n\n【长期记忆】：\n" + "\n".join(f"- {t}" for t in entries)

# 🌟 兜底：只有压缩一直失败、条数远超硬上限时，才把最早的转存进归档文件（细节仍然保留）
def archive_overflow(entries):
    if len(entries) <= MEMORY_HARD_MAX:
        return entries
    keep = entries[-MEMORY_HARD_MAX:]
    moved = entries[:-MEMORY_HARD_MAX]
    try:
        with open(MEMORY_ARCHIVE_FILE, "a", encoding="utf-8") as f:
            for t in moved:
                f.write(t + "\n")
    except Exception:
        return entries          # 归档失败就别丢，宁可 prompt 长一点
    return keep

def archived_count():
    if not os.path.exists(MEMORY_ARCHIVE_FILE):
        return 0
    try:
        with open(MEMORY_ARCHIVE_FILE, "r", encoding="utf-8") as f:
            return sum(1 for line in f if line.strip())
    except Exception:
        return 0

# 🌟 重建人设：记忆统一成“- 条目”，永远不会残留空行和冒号
def rebuild_profile(profile, extra_entry=""):
    core = profile.split("【长期记忆】", 1)[0].strip() if "【长期记忆】" in profile else profile.strip()
    entries = parse_memory_entries(profile)
    if extra_entry and extra_entry not in entries:
        entries.append(extra_entry)
    entries = merge_duplicate_entries(entries)
    entries = archive_overflow(entries)
    return build_profile(core, entries)

# 🌟 记忆太多时：把早期记忆交给模型合并成几条，最近的原样保留。
# 压缩失败/接口不通就原样返回——宁可 prompt 长一点，也绝不删记忆点。
def compress_memory_if_needed(profile, force=False):
    entries = parse_memory_entries(profile)
    if force:
        if len(entries) < 6:
            return profile, False
        keep_recent = max(4, len(entries) // 2)   # 手动压缩：最近一半保持原样
    else:
        if len(entries) <= MEMORY_MAX_ENTRIES:
            return profile, False
        keep_recent = MEMORY_KEEP_RECENT

    old_entries = entries[:-keep_recent]
    recent_entries = entries[-keep_recent:]
    if len(old_entries) < 3:
        return profile, False

    prompt = (
        "下面是我和宝宝之间的【长期记忆】条目。请把它们合并压缩，规则：\n"
        "1. 相似的、重复的事情合并成一条（比如反复撒娇说“爱你一生一世”，只保留一条）。\n"
        "2. 只保留具体发生过的事、约定、喜好、称呼、承诺，不要空泛的抒情。\n"
        "3. 绝对禁止编造原文没有的内容；每条不超过 40 个字。\n"
        f"4. 最多输出 {MEMORY_COMPRESS_MAX_LINES} 条，每行一条，用“- ”开头，不要序号、不要解释。\n\n"
        "记忆条目：\n" + "\n".join("- " + e for e in old_entries)
    )
    try:
        res = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3, max_tokens=400
        )
        raw = res.choices[0].message.content or ""
    except Exception:
        return profile, False          # 网络/接口失败：记忆原样保留，下次再压缩

    merged = []
    for line in raw.split("\n"):
        line = re.sub(r'^(?:[-•·]|\d+[\.\、\)])\s*', '', line).strip()
        line = sanitize_memory(line).strip(" ：:")
        if not line or not re.search(r"[\u4e00-\u9fa5A-Za-z0-9]", line): continue
        line = line[:60]
        if any(line == m or line in m or m in line for m in merged): continue
        merged.append(line)
    merged = merge_duplicate_entries(merged)[:MEMORY_COMPRESS_MAX_LINES]
    if not merged:
        return profile, False

    new_entries = merged + [e for e in recent_entries if e not in merged]
    if len(new_entries) >= len(entries):
        return profile, False
    core = profile.split("【长期记忆】", 1)[0].strip() if "【长期记忆】" in profile else profile.strip()
    return build_profile(core, archive_overflow(new_entries)), True

# 🌟 核心记忆逻辑：去序号、去重、清洗残渣；超过上限时自动压缩早期记忆
def auto_compress_memory(current_profile, new_memory=""):
    if "你现在的名字叫“司徒静秋”" not in current_profile:
        current_profile = DEFAULT_PROFILE + "\n" + current_profile

    clean = ""
    if new_memory:
        if new_memory.strip() in ["无", "没有", "无新记忆", "暂无"]:
            new_memory = ""
        else:
            clean = re.sub(r'^\s*(?:[-•·]|\d+[\.\、\)])\s*', '', new_memory).strip()
            clean = clean.replace("【长期记忆】", "").replace("长期记忆", "").strip()
            clean = sanitize_memory(clean).strip(" ：:")

            # 🌟 去重锁：完全重合、包含关系、或相似度 >=0.85 都不再追加，从源头少攒重复记忆
            for line in parse_memory_entries(current_profile):
                if clean in line or (len(clean) > 4 and line in clean) or _entry_similarity(clean, line) >= 0.85:
                    clean = ""
                    break

    profile = rebuild_profile(current_profile, clean)
    compressed, _changed = compress_memory_if_needed(profile)
    return compressed

# 🌟 记忆校准：对照聊天记录，把记忆“提炼 + 纠错”——
# 删掉聊天记录里完全没有依据 / 明确矛盾的条目，补上聊天里发生过却漏记的事。
# 只做增量修改，拿不准的一律保留；删掉的条目会写进 memory_archive.txt 留档。
def _chat_digest_for_audit(max_chars=None):
    """把最近的聊天记录拼成一段摘要，给记忆校准用。"""
    max_chars = max_chars or MEMORY_AUDIT_MAX_CHARS
    try:
        msgs = st.session_state.get("messages", [])
    except Exception:
        msgs = []
    if len(msgs) <= 1:
        msgs = [{"role": "system", "content": ""}] + load_memory()
    lines = []
    for m in msgs[1:]:
        role = m.get("role")
        if role not in ("user", "assistant"):
            continue
        txt = re.sub(r'\s+', ' ', str(m.get("content", ""))).strip()
        if not txt:
            continue
        if m.get("event"):
            lines.append("〔剧情：" + txt[:40] + "〕")
            continue
        who = "宝宝" if role == "user" else "我"
        _t = str(m.get("time", "")).strip()
        lines.append((f"[{_t}] " if _t else "") + who + "：" + txt[:120])
    digest = "\n".join(lines)
    if len(digest) > max_chars:
        digest = digest[-max_chars:]
        digest = digest.split("\n", 1)[-1]   # 从头是半句话，切掉
    return digest

def _extract_json_object(raw):
    """从模型回复里抠出第一个完整的 JSON 对象（容忍 ```json 包裹和前后废话）。"""
    text = str(raw or "").strip()
    if not text:
        return None
    text = re.sub(r'^```(?:json)?|```$', '', text, flags=re.M).strip()
    start = text.find("{")
    if start < 0:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start:i + 1])
                except Exception:
                    return None
    return None

def save_memory_audit_report(report):
    try:
        with open(MEMORY_AUDIT_FILE, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
    except Exception:
        pass

def load_memory_audit_report():
    if os.path.exists(MEMORY_AUDIT_FILE):
        try:
            with open(MEMORY_AUDIT_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}

def audit_memory_with_chat(force=False):
    """对照聊天记录校准长期记忆，返回报告 dict。失败时记忆原样不动。"""
    profile = load_profile()
    entries = parse_memory_entries(profile)
    report = {"time": get_bj_time().strftime("%Y-%m-%d %H:%M"), "kept": len(entries),
              "dropped": [], "rewritten": [], "added": [], "error": "", "changed": False}
    if len(entries) < 2:
        report["error"] = "长期记忆还太少，先多聊几句再校准"
        return report
    digest = _chat_digest_for_audit()
    if len(digest) < 80:
        report["error"] = "聊天记录太少，先多聊几句再校准"
        return report

    prompt = (
        "你是记忆校对员。下面是【长期记忆】条目和最近的【聊天记录】。\n"
        "请逐条核对，把它们分成四类：\n"
        "1. keep：聊天记录能对上，或属于更早发生的事（聊天记录没覆盖但也不矛盾）——一律保留。\n"
        "2. drop：聊天记录明确否认/没发生过，或明显编造、聊天里找不到任何依据的条目。"
        "拿不准的一律 keep，绝不能因为「聊天记录里没提到」就删。\n"
        "3. rewrite：记错了细节（时间、地点、称呼、事实）的条目，给出更正后的写法。\n"
        f"4. add：聊天记录里发生过、但记忆里漏掉的具体事件/约定/喜好，最多 {MEMORY_AUDIT_MAX_ADD} 条，每条不超过 40 字。\n"
        "只输出 JSON，不要解释：\n"
        '{"keep": ["条目原文"], "drop": [{"entry": "条目原文", "reason": "为什么删"}], '
        '"rewrite": [{"old": "条目原文", "new": "更正后的写法"}], "add": ["新条目"]}\n\n'
        "【长期记忆】\n" + "\n".join("- " + e for e in entries) +
        "\n\n【聊天记录】\n" + digest
    )
    try:
        res = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2, max_tokens=900
        )
        raw = res.choices[0].message.content or ""
    except Exception as e:
        report["error"] = f"校准调用失败：{e}"
        save_memory_audit_report(report)
        return report

    data = _extract_json_object(raw)
    if not isinstance(data, dict):
        report["error"] = "模型没有返回可用的校准结果，本次跳过"
        save_memory_audit_report(report)
        return report

    valid = set(entries)
    drop_map = {}
    _drops = data.get("drop")
    if isinstance(_drops, list):
        for item in _drops:
            if isinstance(item, str):
                item = {"entry": item, "reason": ""}
            if not isinstance(item, dict):
                continue
            entry = str(item.get("entry") or "").strip()
            reason = str(item.get("reason") or "").strip()[:60]
            if entry in valid and entry not in drop_map:
                drop_map[entry] = reason or "聊天记录里没有依据"

    # 安全阀：一次要删超过一半，几乎肯定是模型抽风，整次作废
    if drop_map and len(drop_map) > max(2, len(entries) // 2):
        report["error"] = "模型一次要删太多，已作废本次校准"
        save_memory_audit_report(report)
        return report

    rewrite_map = {}
    _rewrites = data.get("rewrite")
    if isinstance(_rewrites, list):
        for item in _rewrites:
            if not isinstance(item, dict):
                continue
            old = str(item.get("old") or "").strip()
            new = str(item.get("new") or "").strip()
            if old in valid and old not in drop_map and 3 <= len(new) <= 60:
                rewrite_map[old] = new

    adds = []
    _adds = data.get("add")
    if isinstance(_adds, list):
        for item in _adds:
            t = re.sub(r'^\s*(?:[-•·]|\d+[\.\、\)])\s*', '', str(item or "")).strip().strip(" ：:")
            if not (3 <= len(t) <= 60):
                continue
            if any(t in e or (len(t) > 4 and e in t) or _entry_similarity(t, e) >= 0.85 for e in entries):
                continue
            if any(_entry_similarity(t, a) >= 0.85 for a in adds):
                continue
            adds.append(t)
            if len(adds) >= MEMORY_AUDIT_MAX_ADD:
                break

    new_entries = []
    for e in entries:
        if e in drop_map:
            continue
        new_entries.append(rewrite_map.get(e, e))
    new_entries.extend(adds)
    new_entries = merge_duplicate_entries(new_entries)
    new_entries = archive_overflow(new_entries)

    report["dropped"] = [{"entry": k, "reason": v} for k, v in drop_map.items()]
    report["rewritten"] = [{"old": k, "new": v} for k, v in rewrite_map.items()]
    report["added"] = adds
    report["kept"] = len(new_entries) - len(adds)

    if drop_map or rewrite_map or adds or new_entries != entries:
        core = profile.split("【长期记忆】", 1)[0].strip() if "【长期记忆】" in profile else profile.strip()
        new_profile = build_profile(core, new_entries)
        if new_profile.strip() and new_profile.strip() != profile.strip():
            with open(PROFILE_FILE, "w", encoding="utf-8") as f:
                f.write(new_profile)
            try:
                if st.session_state.get("messages"):
                    st.session_state.messages[0]["content"] = new_profile
            except Exception:
                pass
            if drop_map:
                try:
                    with open(MEMORY_ARCHIVE_FILE, "a", encoding="utf-8") as f:
                        for k, v in drop_map.items():
                            f.write(f"[{report['time']} 校准删除] {k}（{v}）\n")
                except Exception:
                    pass
            report["changed"] = True
    save_memory_audit_report(report)
    return report

DIARY_ANGLES = [
    "等你的消息，等了半天才等来一句",
    "自己动手做了一顿饭（或者一碗面）",
    "整理旧照片和旧东西",
    "读完了一本书",
    "下雨，一整天没出门",
    "下楼走了一圈，看到天边的云",
    "深夜戴着耳机听歌",
    "忽然想起和你约好的某件事",
    "收拾房间，把他的东西摆整齐",
    "写了一页字，又划掉重写",
    "看了一部很老的电影",
    "给窗台的绿植浇水，发现长了新叶",
]

def _diary_mood(aff):
    if aff >= 80: return "心里甜甜的，有点想黏着他，又不好意思直说"
    if aff <= 30: return "有点赌气，拉不下脸先开口，但一直在等他"
    return "平静，偶尔走神想起他"

def _today_chat_context(max_lines=12, skip_recent=0):
    """收集今天和宝宝的对话与今天的小插曲——日记必须扣着这些写。
    skip_recent：跳过今天最后 N 条（那部分已经原样在聊天上下文里，避免重复注入）"""
    now = get_bj_time()
    timed_lines, untimed_lines, event_titles = [], [], []
    last_msg_time = ""
    try:
        msgs = st.session_state.get("messages", [])
    except Exception:
        msgs = []
    for m in msgs:
        if m.get("role") == "system":
            continue
        if m.get("event"):
            title = str(m.get("event", "")).strip()
            if title and title not in event_titles:
                event_titles.append(title)
            continue
        txt = re.sub(r'\s+', ' ', str(m.get("content", ""))).strip()
        if not txt:
            continue
        line = ("宝宝说：" if m.get("role") == "user" else "我说：") + txt[:80]
        dt = _parse_msg_time(m.get("time", ""), now)
        if dt is not None and dt.date() == now.date():
            timed_lines.append(line)
            last_msg_time = max(last_msg_time, dt.strftime("%Y-%m-%d %H:%M"))
        elif dt is None:
            untimed_lines.append(line)
    lines = timed_lines if timed_lines else untimed_lines[-6:]
    if skip_recent and skip_recent > 0:
        lines = lines[:-skip_recent]
    return "\n".join(lines[-max_lines:]), "、".join(event_titles[-4:]), last_msg_time

# ================= 3.5 防重复提问 / 当前场景状态 =================
_NORM_STRIP_RE = re.compile(r'[\s，。！？、,.!?…~～\-—·:：;；"“”\'‘’\[\]【】|｜（）()]+')
_ACTION_PAREN_RE = re.compile(r'[\(（].*?[\)）]')
_Q_HINTS = ("什么", "怎么", "为什么", "哪", "几点", "多久", "多少", "是不是",
            "好不好", "要不要", "行不行", "对不对", "吗")

def _plain_text(text):
    """去掉动作括号和标点，只留内容字，用于重复检测。"""
    t = _ACTION_PAREN_RE.sub('', str(text or ""))
    return _NORM_STRIP_RE.sub('', t).strip().lower()

def _similar_text(a, b):
    """两句话是不是“同一个意思”：完全一样、互相包含，或相似度 ≥ 0.82。"""
    if not a or not b:
        return False
    if a == b:
        return True
    if len(a) >= 4 and len(b) >= 4 and (a in b or b in a):
        return True
    try:
        return difflib.SequenceMatcher(None, a, b).ratio() >= 0.82
    except Exception:
        return False

def _extract_questions(text):
    """从她的一段话里挑出问句（问号、句尾“吗”、疑问词都算）。"""
    t = _ACTION_PAREN_RE.sub('', str(text or ""))
    out = []
    for seg in re.split(r'(?<=[。！？?!…])', t):
        seg = seg.strip()
        if len(seg) < 3 or len(seg) > 40:
            continue
        core = seg.rstrip("。！？?!…~ ").strip()
        if len(core) < 2:
            continue
        is_q = seg.rstrip().endswith(("？", "?")) or any(h in core for h in _Q_HINTS)
        if is_q:
            out.append(core[:24])
    return out

def _rebuild_asked_questions(messages=None):
    """幂等地从“今天她说的话”里重建问过的问题清单，不调用模型。"""
    now = get_bj_time()
    if messages is None:
        try:
            messages = st.session_state.get("messages", [])
        except Exception:
            messages = []
    found, keys = [], []
    # 先并入今天已有的清单：聊天记录只保留最近 100 条，只靠重建会丢掉更早问过的问题
    for q in load_asked_questions():
        k = _plain_text(q)
        if len(k) < 3 or any(_similar_text(k, old) for old in keys):
            continue
        keys.append(k)
        found.append(q)
    for m in (messages or []):
        if m.get("role") != "assistant" or m.get("event"):
            continue
        dt = _parse_msg_time(m.get("time", ""), now)
        if dt is None or dt.date() != now.date():
            continue
        for q in _extract_questions(m.get("content", "")):
            k = _plain_text(q)
            if len(k) < 3 or any(_similar_text(k, old) for old in keys):
                continue
            keys.append(k)
            found.append(q)
    found = found[-ASKED_Q_MAX:]
    try:
        with open(ASKED_Q_FILE, "w", encoding="utf-8") as f:
            json.dump({"date": now.strftime("%Y-%m-%d"), "questions": found}, f, ensure_ascii=False)
    except Exception:
        pass
    return found

def load_asked_questions():
    try:
        with open(ASKED_Q_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("date") == get_bj_time().strftime("%Y-%m-%d"):
            return [str(q).strip() for q in data.get("questions", []) if str(q).strip()]
    except Exception:
        pass
    return []

def _asked_questions_hint():
    qs = load_asked_questions()
    if not qs:
        return ""
    recent = "」「".join(qs[-8:])
    return (f"\n【今天你已经问过的问题（禁止再问，换个说法也不行）】：「{recent}」\n"
            "这些已经问过也聊过了，再提就是没话找话。要接话就说你已经知道的部分，或者直接做点别的。")

def load_scene_state():
    try:
        with open(SCENE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("date") == get_bj_time().strftime("%Y-%m-%d"):
            return data
    except Exception:
        pass
    return {}

def save_scene_state(scene="", done=None):
    scene = str(scene or "").strip()[:80]
    done_list = []
    for x in (done or []):
        x = str(x).strip()[:50]
        if x and x not in done_list:
            done_list.append(x)
    done_list = done_list[-SCENE_MAX_DONE:]
    if not scene and not done_list:
        return {}
    now = get_bj_time()
    data = {"date": now.strftime("%Y-%m-%d"), "scene": scene, "done": done_list,
            "updated_at": now.strftime("%Y-%m-%d %H:%M")}
    try:
        with open(SCENE_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
    except Exception:
        pass
    return data

def _scene_hint():
    data = load_scene_state()
    scene = str(data.get("scene", "") or "").strip()
    done = [str(x) for x in (data.get("done") or []) if str(x).strip()]
    lines = []
    if scene:
        # 🕰️ 场景记忆会过期：太久没更新（比如凌晨的“浴室洗澡”到了清晨还在用）就不再硬塞给模型
        _expired = False
        try:
            _upd = datetime.datetime.strptime(data.get("updated_at", ""), "%Y-%m-%d %H:%M")
            _age_min = (get_bj_time() - _upd).total_seconds() / 60.0
            if _age_min > SCENE_TTL_MINUTES:
                _expired = True
        except Exception:
            pass
        # 🔍 场景和最近几条对话对不上（场景里提到的地点，最近没人提）→ 也当成过期
        if not _expired:
            try:
                _recent_txt = " ".join(
                    _plain_text(m.get("content", "")) for m in st.session_state.get("messages", [])[1:][-6:]
                )
                if len(_recent_txt.strip()) >= 6:
                    _loc_words = ["浴室", "洗澡", "厨房", "客厅", "卧室", "床上", "沙发", "阳台",
                                  "门外", "门口", "楼下", "车里", "公司", "学校", "超市", "公园",
                                  "餐厅", "餐桌", "医院", "电梯", "商场"]
                    _scene_locs = [w for w in _loc_words if w in scene]
                    if _scene_locs and not any(w in _recent_txt for w in _scene_locs):
                        _expired = True
            except Exception:
                pass
        if _expired:
            lines.append("【场景提示】：你记得的那个旧场景（" + scene +
                         "）已经过去了，别再接着演；按宝宝最近这几句话里你们实际所在的地方来。")
        else:
            lines.append(f"【当前场景（必须顺着往下演，不要重新开场）】：{scene}")
    if done:
        lines.append("【今天已经聊定的事（不要再确认、不要再重问）】：" + "；".join(done))
    return ("\n" + "\n".join(lines)) if lines else ""

def _recent_reply_signatures(limit=8):
    sigs = []
    for m in st.session_state.get("messages", [])[1:]:
        if m.get("role") != "assistant" or m.get("event"):
            continue
        sigs.append(_plain_text(m.get("content", "")))
    return [s for s in sigs if s][-limit:]

def _repeat_issue(text):
    """这句话有没有在重复：整句复读 / 又问了今天问过的问题。返回原因或 None。"""
    if not str(text or "").strip():
        return None
    sig = _plain_text(text)
    if len(sig) >= 5:
        for old in _recent_reply_signatures(8):
            if len(old) >= 5 and _similar_text(sig, old):
                return "你这句话和刚才说过的几乎一模一样"
    for q in _extract_questions(text):
        k = _plain_text(q)
        for old_q in load_asked_questions():
            if _similar_text(k, _plain_text(old_q)):
                return f"“{q[:18]}”这件事今天已经问过了"
    return None

def _stream_reply(context_messages, placeholder, max_tokens=120):
    full = ""
    response = client.chat.completions.create(
        model=LLM_MODEL, messages=context_messages,
        temperature=1.0, stream=True, max_tokens=max_tokens)
    for chunk in response:
        delta = chunk.choices[0].delta.content
        if delta:
            full += delta
            placeholder.markdown(full + "▌")
    return full.strip()

def _reply_with_guard(context_messages, placeholder, max_tokens=120):
    """先正常回一句；如果她在复读或者重问今天问过的事，就带着纠正指令重生成一次。"""
    text = _stream_reply(context_messages, placeholder, max_tokens)
    issue = _repeat_issue(text) if text else None
    if not issue:
        return text
    fix_prompt = (f"【纠正指令】{issue}。绝对不许重复，也不许换汤不换药地再问一次；"
                  "直接接着宝宝最后那句话往下说：写一个新动作，或者说一件新信息，问句改成陈述句或干脆不问。")
    try:
        retry = _stream_reply(context_messages + [{"role": "system", "content": fix_prompt}], placeholder, max_tokens)
        if retry:
            return retry
    except Exception:
        pass
    return text

def _parse_learn_output(raw):
    """解析“记忆 + SCENE 场景”两行输出，返回 (记忆文本, 场景dict 或 None)。"""
    raw = str(raw or "").strip()
    scene_data = None
    kept = []
    for line in [x.strip() for x in raw.splitlines() if x.strip()]:
        m = re.match(r'^(?:SCENE|场景)\s*[:：]\s*(\{.*\})\s*$', line, re.IGNORECASE)
        if m:
            try:
                obj = json.loads(m.group(1))
            except Exception:
                obj = None
            if isinstance(obj, dict):
                done_raw = obj.get("done")
                scene_data = {
                    "scene": str(obj.get("scene", "") or ""),
                    "done": [str(x) for x in done_raw if str(x).strip()] if isinstance(done_raw, list) else [],
                }
            continue
        if re.match(r'^(?:SCENE|场景)\s*[:：]', line, re.IGNORECASE):
            continue
        line = re.sub(r'^(?:记忆|MEMORY)\s*[:：]\s*', '', line, flags=re.IGNORECASE)
        kept.append(line)
    return "\n".join(kept).strip(), scene_data

def _load_diary_meta():
    try:
        with open(DIARY_META_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}

def _save_diary_meta(msg_count):
    try:
        now = get_bj_time()
        with open(DIARY_META_FILE, "w", encoding="utf-8") as f:
            json.dump({"date": now.strftime("%Y-%m-%d"),
                       "gen_at": now.strftime("%Y-%m-%d %H:%M:%S"),
                       "epoch": time.time(),
                       "msg_count": msg_count}, f, ensure_ascii=False)
    except Exception:
        pass

def _diary_needs_refresh(last_msg_time):
    """同一天里，日记生成之后又聊了新内容、且隔了够久，就重写今天的日记"""
    if not last_msg_time:
        return False
    meta = _load_diary_meta()
    gen_at = str(meta.get("gen_at", "") or "")
    if not gen_at or last_msg_time <= gen_at[:16]:
        return False
    try:
        return (time.time() - float(meta.get("epoch", 0))) >= DIARY_REFRESH_MIN_SEC
    except Exception:
        return False

def _diary_context_snippets():
    """取今天聊天、今天的小插曲和长期记忆，让日记像真的发生过这一天的事"""
    chat_snippet, event_snippet, last_msg_time = _today_chat_context(max_lines=24)
    memory_lines = []
    try:
        memory_lines = ["- " + e[:50] for e in parse_memory_entries(load_profile())[-4:]]
    except Exception:
        pass
    return chat_snippet, event_snippet, "\n".join(memory_lines), last_msg_time

def _gen_diary_once(prompt):
    res = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=1.0,
        max_tokens=800
    )
    text = (res.choices[0].message.content or "").strip()
    # 防模型自作主张加标题/日期
    text = re.sub(r'^\s*#{1,6}\s*[^\n]*\n+', '', text)
    text = re.sub(r'^\s*(?:日记|私人日记|小日记)\s*[：:]\s*', '', text)
    return text.strip()

def load_or_generate_diary():
    today = get_bj_time().strftime("%Y-%m-%d")
    chat_snippet, event_snippet, memory_snippet, last_msg_time = _diary_context_snippets()
    cached_text = ""
    if os.path.exists(DIARY_FILE):
        with open(DIARY_FILE, "r", encoding="utf-8") as f:
            data = f.read().split("\n", 1)
        if len(data) == 2 and data[0] == today:
            cached_text = data[1]
    # 同一天：没有新对话就直接用；有新对话且隔了够久，就跟着对话重写
    if cached_text and not _diary_needs_refresh(last_msg_time):
        return cached_text 

    now = get_bj_time()
    weekday = "星期" + "一二三四五六日"[now.weekday()]
    time_context = now.strftime("%Y年%m月%d日 %H:%M")
    city = load_city() or ""
    weather = get_weather(city) if city else ""
    angle = random.choice(DIARY_ANGLES)
    mood = _diary_mood(load_affection())

    try:
        diary_prompt = f"""
你是司徒静秋，20岁的女孩，正在写只给自己看的私人日记——不是小作文，不是给别人看的文案。
（“宝宝”指的是你的男朋友，不是孩子。你没有怀孕，也没有小孩。）

【此刻】
- 时间：{time_context}（{weekday}）
- 城市：{city or "家里"}
- 天气：{weather or "不知道外面什么天气，窗子关着"}
- 你现在的心情：{mood}

【今天和宝宝的对话】（最重要：日记必须扣住这里的真实内容）
{chat_snippet or "（今天还没怎么和宝宝说话）"}

【今天的小插曲】（有的话就顺着这个情绪写，没有就不提）
{event_snippet or "（没有）"}

【长期记忆里发生过的事】（挑 0~1 件自然提起，别罗列）
{memory_snippet or "（暂时没有）"}

【今天可顺带写的小事】（对话内容够多就不用它；用来补足“这一天”的生活感）
{angle}

写法要求：
1. 200~320 字，分 2~4 段：先写此刻的场景，再写今天做过的小事，最后写藏在心里的想法。
2. 【核心要求】日记必须和【今天和宝宝的对话】有直接联系：写出他说过的某句话、你们今天聊的那件事、你当时没表现出来的反应。让人一看就知道这是“今天聊完之后写的”——禁止只写“今天也想他”这种空泛想念。
3. 如果今天聊到拌嘴、吃醋、撒娇或说晚安，日记收尾要顺着那个情绪，可以嘴硬，也可以露一点心软。
4. 必须具体：动作、看到的东西、听到的声音、食物的味道；不要“总之/总而言之/这一刻我明白了”这类总结腔。
5. 语气温婉、略带傲娇，偶尔自嘲或逞强；称呼男朋友为“宝宝”。
6. 时间和天气最多自然出现一次，不要反复报天气。
7. 只输出日记正文：不要标题、不要日期、不要“日记：”开头、不要引号包住全文。
8. 绝对禁止怀孕、生子、带娃等剧情。
"""
        diary_text = _gen_diary_once(diary_prompt)
        if len(diary_text) < 100:
            # 太短就再要一次，明确要求写长、写具体
            diary_text = _gen_diary_once(
                diary_prompt + "\n\n（上一版写得太短太笼统了，请重新写：至少 250 字，"
                "把场景、动作、小事、心里话都写具体。）"
            )
        if len(diary_text) < 30:
            raise ValueError("日记太短")
    except:
        talk_hint = ""
        if chat_snippet:
            _talk_lines = [ln for ln in chat_snippet.splitlines() if ln.startswith("宝宝说：")] or chat_snippet.splitlines()
            _last_talk = re.sub(r'^(宝宝说|我说)：', '', _talk_lines[-1]).strip()
            talk_hint = f"他今天说“{_last_talk[:24]}”，我没接话，却记了很久。"
        diary_text = (
            f"晚上的风有点凉，把窗子关小了一点。{('今天' + city + '的天色一直灰着，') if city else ''}"
            "本来想等宝宝先说句话，结果手机翻来覆去看了好几遍，也没有动静。\n\n"
            "白天做了些不值得一提的小事，收拾了桌子，煮了点吃的，心里却总像留着一块地方空着。"
            f"我嘴上不说，其实一直在想他今天有没有好好吃饭。{talk_hint}\n\n"
            "算了，不写了。等明天他要是还不主动，我就……哼。"
        )

    with open(DIARY_FILE, "w", encoding="utf-8") as f:
        f.write(f"{today}\n{diary_text}")
    _save_diary_meta(len(st.session_state.get("messages", [])))
    return diary_text

def load_affection():
    if os.path.exists(AFFECTION_FILE):
        with open(AFFECTION_FILE, "r", encoding="utf-8") as f:
            try: return int(f.read().strip())
            except: return 50
    return 50

def save_affection(score):
    score = max(0, min(100, score))
    with open(AFFECTION_FILE, "w", encoding="utf-8") as f: f.write(str(score))
    return score

def load_voice():
    if os.path.exists(VOICE_FILE):
        with open(VOICE_FILE, "r", encoding="utf-8") as f: 
            voice = f.read().strip()
            if "Xiaochen" in voice or "HsiaoChen" in voice or "Xiaobei" in voice: return "zh-CN-XiaoxiaoNeural"
            return voice
    return "zh-CN-XiaoxiaoNeural"

def save_voice(voice_id):
    with open(VOICE_FILE, "w", encoding="utf-8") as f: f.write(voice_id)

def load_avatar():
    if os.path.exists(AVATAR_FILE):
        with open(AVATAR_FILE, "r", encoding="utf-8") as f: return f.read().strip()
    return "👧"

def save_avatar(base64_str):
    with open(AVATAR_FILE, "w", encoding="utf-8") as f: f.write(base64_str)

def load_user_avatar():
    if os.path.exists(USER_AVATAR_FILE):
        with open(USER_AVATAR_FILE, "r", encoding="utf-8") as f: return f.read().strip()
    return "🧑"

def save_user_avatar(base64_str):
    with open(USER_AVATAR_FILE, "w", encoding="utf-8") as f: f.write(base64_str)

def load_city():
    if os.path.exists(CITY_FILE):
        with open(CITY_FILE, "r", encoding="utf-8") as f: return f.read().strip()
    return ""

def save_city(city):
    with open(CITY_FILE, "w", encoding="utf-8") as f: f.write(city)

def load_quota():
    today = get_bj_time().strftime("%Y-%m-%d")
    if os.path.exists(QUOTA_FILE):
        with open(QUOTA_FILE, "r", encoding="utf-8") as f:
            data = f.read().split(",")
            if len(data) == 2 and data[0] == today: return int(data[1])
    return 0

def save_quota(count):
    today = get_bj_time().strftime("%Y-%m-%d")
    with open(QUOTA_FILE, "w", encoding="utf-8") as f: f.write(f"{today},{count}")

# ================= 3.0.1 额度（v31）：每天聊几句 / 她主动几次 =================
def _int_setting(key, default):
    """从 settings.json 读一个整数开关；读坏了就用默认值，绝不抛异常。"""
    try:
        return int(str(load_settings().get(key, default)).strip())
    except Exception:
        return int(default)

def daily_msg_cap():
    """每天最多回复多少条宝宝的消息。0 = 不限。"""
    return max(0, min(2000, _int_setting("daily_msg_cap", DAILY_MSG_CAP_DEFAULT)))

def proactive_daily_cap():
    """她每天最多主动开口多少次。0 = 不限。"""
    return max(0, min(200, _int_setting("proactive_daily_cap", PROACTIVE_CAP_DEFAULT)))

def quota_ok(count):
    """今天的主动开口次数还没用完就算 OK；设成 0 表示不限。"""
    cap = proactive_daily_cap()
    try:
        count = int(count)
    except Exception:
        count = 0
    return True if cap <= 0 else count < cap

def load_daily_usage():
    """返回 {'date': 'YYYY-MM-DD', 'user_msgs': N, 'api_calls': M}；跨天自动归零。"""
    today = get_bj_time().strftime("%Y-%m-%d")
    try:
        if os.path.exists(DAILY_USAGE_FILE):
            with open(DAILY_USAGE_FILE, "r", encoding="utf-8") as f:
                parts = f.read().strip().split(",")
            if len(parts) >= 3 and parts[0] == today:
                return {"date": today, "user_msgs": int(parts[1]), "api_calls": int(parts[2])}
    except Exception:
        pass
    return {"date": today, "user_msgs": 0, "api_calls": 0}

def save_daily_usage(usage):
    today = get_bj_time().strftime("%Y-%m-%d")
    out = {"date": today,
           "user_msgs": int((usage or {}).get("user_msgs", 0) or 0),
           "api_calls": int((usage or {}).get("api_calls", 0) or 0)}
    try:
        with open(DAILY_USAGE_FILE, "w", encoding="utf-8") as f:
            f.write(f"{out['date']},{out['user_msgs']},{out['api_calls']}")
    except Exception:
        pass
    return out

def bump_daily_usage(user_msg=0, api_call=0):
    """记一笔今天的用量（写盘失败也不影响聊天）。"""
    u = load_daily_usage()
    u["user_msgs"] = int(u.get("user_msgs", 0)) + int(user_msg)
    u["api_calls"] = int(u.get("api_calls", 0)) + int(api_call)
    return save_daily_usage(u)

def quota_summary_text():
    """给设置面板显示的一行额度状态。"""
    u = load_daily_usage()
    msg_cap = daily_msg_cap()
    pro_cap = proactive_daily_cap()
    msg_txt = f"{u.get('user_msgs', 0)}/{msg_cap}" if msg_cap > 0 else f"{u.get('user_msgs', 0)}/不限"
    pro_txt = f"{load_quota()}/{pro_cap}" if pro_cap > 0 else f"{load_quota()}/不限"
    return f"今天已聊 {msg_txt} 句 · 她已主动开口 {pro_txt} 次"

# ================= 3.1 好感度剧情事件 =================
def affection_tier(score):
    try:
        score = max(0, min(100, int(score)))
    except Exception:
        score = 50
    if score >= 80: return 3
    if score >= 50: return 2
    if score >= 30: return 1
    return 0

def load_event_state():
    state = {"last_tier": -1, "triggered": [], "last_trigger_ts": 0,
             "day": "", "count_today": 0, "history": []}
    if os.path.exists(EVENT_STATE_FILE):
        try:
            with open(EVENT_STATE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                state.update(data)
        except Exception:
            pass
    if not isinstance(state.get("triggered"), list): state["triggered"] = []
    if not isinstance(state.get("history"), list): state["history"] = []
    return state

def save_event_state(state):
    try:
        with open(EVENT_STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)
    except Exception:
        pass

def _parse_event_script(raw):
    """解析模型输出：【标题】xxx / 【台词】a|b|c → (title, chunks)。
    格式不合格就返回 (None, [])，由调用方回退到固定母本，保证剧情永远不会空。"""
    if not isinstance(raw, str) or not raw.strip(): return None, []
    text = raw.replace("\r", "").strip()
    m_body = re.search(r'【台词】[：:]?\s*(.+)', text, re.S)
    if not m_body: return None, []
    m_title = re.search(r'【标题】[：:]?\s*([^\n【]+)', text)
    title = (m_title.group(1).strip() if m_title else "").strip("：: ")
    if len(title) > 16: title = title[:16]
    chunks = []
    for c in re.split(r'[|｜\n]+', m_body.group(1)):
        c = c.strip()
        if not c or "【" in c: continue
        if len(c) > 40: return None, []
        chunks.append(c)
    if not chunks: return None, []
    return (title or None), chunks[:3]

def _recent_scene_messages(limit=8):
    """取最近几条真实聊天（剔除剧情气泡本身），用于让剧情贴合当下的对话情景。"""
    msgs = [m for m in st.session_state.get("messages", [])[1:]
            if m.get("role") in ("user", "assistant") and not m.get("event")]
    return msgs[-limit:]

def _ask_event_script(direction_block, tier, milestone=False):
    """把“情绪方向 + 最近对话”交给模型，写一段贴合当下的小剧情。
    返回 (title, chunks)；任何失败都返回 (None, [])。"""
    scene_msgs = _recent_scene_messages()
    if not scene_msgs: return None, []
    try:
        now = get_bj_time()
        slot_name, slot_rule = get_time_slot(now.hour)
        scene = "\n".join(
            f"{'宝宝' if m['role'] == 'user' else '我'}：{str(m.get('content', ''))[:80]}"
            for m in scene_msgs
        )
        sys_prompt = (load_profile() + f"\n【当前现实时间】：{now.strftime('%Y年%m月%d日 %H:%M')}。")
        # 🌟 剧情也要对准时间：隔了很久再触发，不能接着昨晚的睡前戏演
        sys_prompt += _time_gap_hint(now)
        sys_prompt += _scene_hint() + _asked_questions_hint()
        extra = "（这是关系升级的重要时刻，台词要让关系明显更进一步）" if milestone else ""
        prompt = (
            f"【你和宝宝最近的真实对话】\n{scene}\n\n"
            f"【现在要顺着这段对话，自然地发生一个小剧情{extra}】\n{direction_block}\n"
            f"【当前关系】{EVENT_TIER_NAMES.get(tier, '')}，好感度 {st.session_state.get('affection', 50)}/100。\n\n"
            "【硬性要求】\n"
            "1. 必须顺着最后一句对话往下写，像同一场戏里自然发生的下一幕，不能突然换话题或换场景。\n"
            "2. 如果这个情绪方向和当前对话完全接不上（例如宝宝刚说要睡觉，就别写吃醋），就换成本次对话里最自然的情绪，标题一起改。\n"
            "3. 不要复述宝宝刚说过的话，也不要问已经问过的问题；不要出现“剧情”“事件”“系统”“AI”这些词。\n"
            "4. 一共 2 到 3 句，每句不超过 20 个字；动作写在括号里、不超过 6 个字；句尾不用句号。\n"
            "5. 输出格式：第一行用【标题】开头加 4~8 字小标题；第二行用【台词】开头，句子之间用 | 分隔。\n"
            f"6. 台词要符合现在的时段：现在是{slot_name}，只做这个时间点该做的事，不要写和当前时间矛盾的场景。\n\n"
            "【输出示例】\n【标题】舍不得你睡\n【台词】（拉住你的衣角）……| 再陪我一会儿……| 就一小会儿……"
        )
        res = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "system", "content": sys_prompt},
                      {"role": "user", "content": prompt}],
            temperature=1.0,
            max_tokens=160,
        )
        return _parse_event_script(res.choices[0].message.content)
    except Exception:
        return None, []

def compose_event(event, tier, milestone=False):
    """把固定母本改写成贴合当前对话的版本（失败就用母本原文）。"""
    fallback_title = event.get("title", "突发小剧情")
    fallback_chunks = [c.strip() for c in re.split(r'[|｜\n]', event.get("text", "")) if c.strip()]
    if not st.session_state.get("event_context_fit", True):
        return fallback_title, fallback_chunks
    direction = (
        f"情绪内核：『{fallback_title}』\n"
        f"参考母本（只借情绪，不要照抄，也不要突然换场景）：{event.get('text', '')}"
    )
    title, chunks = _ask_event_script(direction, tier, milestone)
    if chunks: return (title or fallback_title), chunks
    return fallback_title, fallback_chunks

def compose_free_event(tier):
    """母本演完之后：随机挑一个情绪方向，让模型即兴写一段母本里没有的新剧情。"""
    if not st.session_state.get("event_context_fit", True): return None, []
    directions = EVENT_FREE_DIRECTIONS.get(tier) or []
    if not directions: return None, []
    direction = (
        f"情绪内核：『{random.choice(directions)}』\n"
        "这一次没有参考母本，请自己编一个具体的小场面（一个动作 + 一两句话），"
        "不要写成抽象的抒情，也不要重复最近聊过的事。"
    )
    return _ask_event_script(direction, tier)

def fire_event(event, state, now, source="random", composed=None):
    """把一条剧情事件写进聊天记录，并结算好感度、写入事件状态。
    composed=(title, chunks) 时直接使用现成台词（即兴剧情），不再走母本改写。"""
    now_str = now.strftime("%m-%d %H:%M")
    tier = affection_tier(st.session_state.get("affection", 50))
    if composed:
        title, chunks = composed
    else:
        title, chunks = compose_event(event, tier, milestone=(source == "milestone"))
    if not chunks: return False

    for chunk in chunks:
        audio_b64, _ = generate_audio_base64(chunk, load_voice())
        new_msg = {"role": "assistant", "content": chunk, "time": now_str, "event": title}
        if audio_b64: new_msg["audio"] = audio_b64
        st.session_state.messages.append(new_msg)

    if event.get("delta"):
        st.session_state.affection = save_affection(st.session_state.affection + int(event["delta"]))

    if event["id"] not in state["triggered"]:
        state["triggered"].append(event["id"])
    state["last_trigger_ts"] = now.timestamp()
    state["day"] = now.strftime("%Y-%m-%d")
    state["count_today"] = int(state.get("count_today", 0)) + 1
    state["history"] = (state["history"] + [{
        "title": title,
        "time": now.strftime("%Y-%m-%d %H:%M"),
        "aff": st.session_state.affection,
    }])[-20:]
    save_event_state(state)
    save_memory(st.session_state.messages)

    st.session_state.last_event = {"title": title, "time": now_str}
    st.toast(f"🎬 触发剧情：{title}", icon="🎬")
    if source == "milestone":
        st.balloons()
    return True

def check_events(force=False):
    """每轮聊天开头调用：先判定跨档里程碑，再判定是否随机触发剧情。
    force=True 给面板里的“测试触发”按钮用，跳过冷却、每日上限和概率。
    随机剧情只跟着用户消息走（event_check_pending），不在 60 秒定时刷新里空转。"""
    pending = bool(st.session_state.pop("event_check_pending", False))
    if not force and not st.session_state.get("event_enabled", True):
        return False
    try:
        tier = affection_tier(st.session_state.get("affection", 50))
        state = load_event_state()
        now = get_bj_time()
        prev_tier = int(state.get("last_tier", -1))

        # 1) 好感度升档：里程碑剧情必触发，同一档一辈子只弹一次
        if tier > prev_tier:
            state["last_tier"] = tier
            milestone = MILESTONE_EVENTS.get(tier)
            if milestone and milestone["id"] not in state["triggered"]:
                fire_event(milestone, state, now, source="milestone")
                # 跳过的低档里程碑一并标记，避免以后掉档再升档时补弹
                for t, m in MILESTONE_EVENTS.items():
                    if t < tier and m["id"] not in state["triggered"]:
                        state["triggered"].append(m["id"])
                save_event_state(state)
                return True
            save_event_state(state)
            return False

        # 好感度掉档：只记录新档位，不触发（等再升上来才会有里程碑）
        if tier < prev_tier:
            state["last_tier"] = tier
            save_event_state(state)
            return False

        # 2) 同档随机剧情
        if not pending and not force:
            return False
        if not force:
            if now.timestamp() - float(state.get("last_trigger_ts") or 0) < EVENT_COOLDOWN_SEC:
                return False
            today = now.strftime("%Y-%m-%d")
            if state.get("day") != today:
                state["day"] = today
                state["count_today"] = 0
            if int(state.get("count_today", 0)) >= EVENT_DAILY_CAP:
                save_event_state(state)
                return False
            if random.random() > EVENT_RANDOM_CHANCE.get(tier, 0.05):
                return False

        # 母本还没演完：优先演没演过的那几条
        pool = EVENT_POOLS.get(tier, [])
        fresh = [e for e in pool if e["id"] not in state["triggered"]]
        if fresh:
            return fire_event(random.choice(fresh), state, now,
                              source="manual" if force else "random")

        # 母本全演过了：让模型按随机情绪方向即兴写一段全新的，写不出来再重复母本兜底
        title, chunks = compose_free_event(tier)
        if chunks:
            free_event = {"id": f"free_{int(now.timestamp())}", "title": title,
                          "delta": EVENT_FREE_DELTA.get(tier, 2), "text": ""}
            return fire_event(free_event, state, now, source="free", composed=(title, chunks))
        if not pool:
            return False
        return fire_event(random.choice(pool), state, now,
                          source="manual" if force else "random")
    except Exception:
        return False

# 🌟 设置落盘：刷新页面 / 重开浏览器 / 换设备回来，开关都还在
def load_settings():
    if os.path.exists(SETTINGS_FILE):
        try:
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, dict) else {}
        except Exception:
            return {}
    return {}

def save_settings(**kwargs):
    data = load_settings()
    data.update(kwargs)
    try:
        with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception:
        pass

# ================= 4.1 自动存档：整套记忆的本地快照 =================
def _autosave_index():
    """读取存档清单；清单丢了/坏了就按文件名重建（只读目录，不读文件内容）。"""
    items = []
    try:
        with open(AUTOSAVE_INDEX, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            items = [d for d in data if isinstance(d, dict) and d.get("file")]
    except Exception:
        items = []
    items = [d for d in items if os.path.exists(os.path.join(AUTOSAVE_DIR, d["file"]))]
    if not items and os.path.isdir(AUTOSAVE_DIR):
        for fn in os.listdir(AUTOSAVE_DIR):
            if not (fn.startswith("autosave_") and fn.endswith(".json")):
                continue
            ts = fn[len("autosave_"):-len(".json")]
            saved = f"{ts[0:4]}-{ts[4:6]}-{ts[6:8]} {ts[9:11]}:{ts[11:13]}:{ts[13:15]}"
            items.append({"file": fn, "saved_at": saved, "chat_count": 0, "affection": 0})
    items.sort(key=lambda d: str(d.get("saved_at", "")))
    return items

def list_autosaves():
    """返回 [(路径, 时间字符串, 消息条数, 好感度)]，最新的在前。"""
    out = []
    for d in reversed(_autosave_index()):
        out.append((os.path.join(AUTOSAVE_DIR, d["file"]), str(d.get("saved_at", "")),
                    int(d.get("chat_count", 0) or 0), int(d.get("affection", 0) or 0)))
    return out

def auto_save_snapshot(force=False):
    """把当前所有记忆文件打包成一份快照。非强制时按 AUTOSAVE_MIN_SEC 节流。
    返回快照路径；因为节流或其他原因没存则返回 None。"""
    try:
        now = get_bj_time()
        os.makedirs(AUTOSAVE_DIR, exist_ok=True)
        items = _autosave_index()
        if items and not force:
            newest_path = os.path.join(AUTOSAVE_DIR, items[-1]["file"])
            try:
                if now.timestamp() - os.path.getmtime(newest_path) < AUTOSAVE_MIN_SEC:
                    return None
            except OSError:
                pass
        files = {}
        for name in AUTOSAVE_FILES:
            try:
                if os.path.exists(name):
                    with open(name, "r", encoding="utf-8") as f:
                        files[name] = f.read()
            except Exception:
                continue
        if not files:
            return None
        saved_at = now.strftime("%Y-%m-%d %H:%M:%S")
        fname = f"autosave_{now.strftime('%Y%m%d_%H%M%S')}_{int(now.timestamp() * 1000) % 1000:03d}.json"
        target = os.path.join(AUTOSAVE_DIR, fname)
        tmp = target + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"version": 1, "saved_at": saved_at, "files": files}, f, ensure_ascii=False)
        os.replace(tmp, target)
        chat_count, affection = 0, 50
        try:
            chat_count = len(json.loads(files.get(MEMORY_FILE, "[]")))
        except Exception:
            pass
        try:
            affection = int((files.get(AFFECTION_FILE) or "50").strip() or 50)
        except Exception:
            pass
        items.append({"file": fname, "saved_at": saved_at,
                      "chat_count": chat_count, "affection": affection})
        while len(items) > AUTOSAVE_KEEP:
            old = items.pop(0)
            try:
                os.remove(os.path.join(AUTOSAVE_DIR, old["file"]))
            except OSError:
                pass
        with open(AUTOSAVE_INDEX, "w", encoding="utf-8") as f:
            json.dump(items, f, ensure_ascii=False, indent=2)
        return target
    except Exception:
        return None

def _reload_session_from_disk():
    """恢复存档 / 导入记忆后，把内存里的会话状态和磁盘对齐。"""
    profile = load_profile()
    chat = load_memory()
    st.session_state.messages = [{"role": "system", "content": profile}] + chat
    st.session_state.affection = load_affection()
    st.session_state.last_event = None
    st.session_state.event_check_pending = False
    st.session_state.playing_game = False
    st.session_state.history_page = 0
    st.session_state.asked_rebuilt = False
    st.session_state.last_interaction = time.time()
    st.session_state.user_msg_count = len([m for m in chat if m.get("role") == "user"])
    _saved = load_settings()
    st.session_state.voice_enabled = bool(_saved.get("voice_enabled", True))
    st.session_state.disable_auto = bool(_saved.get("disable_auto", False))
    st.session_state.event_enabled = bool(_saved.get("event_enabled", True))
    st.session_state.event_context_fit = bool(_saved.get("event_context_fit", True))
    st.session_state.photo_enabled = bool(_saved.get("photo_enabled", True))
    st.session_state.photo_look = str(_saved.get("photo_look", "") or PHOTO_LOOK)
    st.session_state.photo_ref_url = str(_saved.get("photo_ref_url", "") or "")
    st.session_state.last_photo_ts = 0
    try:
        _rebuild_asked_questions(chat)
    except Exception:
        pass

def restore_autosave(path):
    """从一份快照恢复全部记忆文件；只认白名单文件，防止被伪造的存档写到别处。"""
    try:
        with open(path, "r", encoding="utf-8") as f:
            bundle = json.load(f)
        files = bundle.get("files")
        if not isinstance(files, dict) or not files:
            return False
        for name, content in files.items():
            if name not in AUTOSAVE_FILES or not isinstance(content, str):
                continue
            try:
                with open(name, "w", encoding="utf-8") as f:
                    f.write(content)
            except Exception:
                pass
        _reload_session_from_disk()
        return True
    except Exception:
        return False

@st.cache_data(ttl=3600)
def get_weather(city):
    if not city: return ""
    try:
        encoded_city = requests.utils.quote(city)
        res = requests.get(f"https://wttr.in/{encoded_city}?format=j1", timeout=3)
        data = res.json()
        desc = data['current_condition'][0]['weatherDesc'][0]['value']
        temp = data['current_condition'][0]['temp_C']
        desc_cn = {"Sunny": "晴", "Clear": "晴", "Partly cloudy": "多云", "Cloudy": "阴", "Overcast": "阴", "Rain": "下雨", "Light rain": "小雨", "Heavy rain": "大雨", "Snow": "下雪"}
        desc_text = next((v for k, v in desc_cn.items() if k in desc), desc)
        return f"当前{city}的天气是{desc_text}，气温{temp}度。"
    except: return ""

# ================= 4.2 她发照片：先想画面，再让智谱 CogView-3-Flash 画出来（免费） =================
PHOTO_MARKER_RE = re.compile(r'[【\[]照片[：:]\s*([^】\]]{1,60})[】\]]')

def _is_photo_request(text):
    """宝宝是不是在要照片：支持 /发照片 这种命令，也支持“让我看看你/发自拍”这种日常说法。"""
    t = (text or "").strip()
    if not t:
        return False
    if t in PHOTO_COMMANDS:
        return True
    return any(k in t for k in PHOTO_KEYWORDS)

def _photo_recent_context(n=12):
    """把最近几句聊天压成小抄，给“想画面”的模型看。"""
    try:
        msgs = st.session_state.get("messages", [])
    except Exception:
        msgs = []
    lines = []
    for m in msgs[-n:]:
        if m.get("role") not in ("user", "assistant"):
            continue
        txt = re.sub(r'\s+', ' ', str(m.get("content") or "")).strip()
        txt = PHOTO_MARKER_RE.sub("", txt).strip()
        if txt:
            lines.append(("宝宝：" if m["role"] == "user" else "她：") + txt[:60])
    return "\n".join(lines)

def _photo_scene_prompt(hint=""):
    """让大模型根据“现在几点 + 刚才聊了什么”写一句照片画面描述。"""
    now = get_bj_time()
    slot_name, _ = get_time_slot(now.hour)
    context = _photo_recent_context()
    base = f"照片主题（必须体现）：{hint}。" if hint else "照片主题：她此刻随手拍给男朋友看的生活照。"
    ask = ("你是他的女朋友，正在用手机给他拍一张生活照。\n"
           f"{base}\n"
           f"现在的时间：{now.strftime('%m月%d日 %H:%M')}（{slot_name}）。\n"
           f"最近的聊天：\n{context or '（刚开始聊）'}\n\n"
           "请写一句 40 字以内的中文画面描述，只写画面：她在哪、在做什么、光线和氛围。"
           "不要引号，不要解释，不要出现“照片”两个字，不用写机位。")
    try:
        r = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": ask}],
            temperature=1.0, max_tokens=80)
        scene = (r.choices[0].message.content or "").strip()
    except Exception:
        scene = ""
    scene = scene.strip('“”"\'。 \n')
    if not scene:
        scene = "靠窗的房间里，暖黄灯光，她举着手机对着镜头浅浅地笑，自拍视角"
    return scene

def _keep_photo_file(raw_bytes):
    """顺手在本地留一份原图（方便回看），太久远的自动删。"""
    try:
        os.makedirs(PHOTO_DIR, exist_ok=True)
        name = ("photo_" + get_bj_time().strftime("%Y%m%d_%H%M%S") + "_"
                + uuid.uuid4().hex[:4] + ".jpg")
        with open(os.path.join(PHOTO_DIR, name), "wb") as f:
            f.write(raw_bytes)
        files = [os.path.join(PHOTO_DIR, x) for x in os.listdir(PHOTO_DIR) if x.lower().endswith(".jpg")]
        files.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        for old in files[PHOTO_KEEP:]:
            try:
                os.remove(old)
            except Exception:
                pass
    except Exception:
        pass

def _photo_ref_url():
    try:
        if st.session_state.get("photo_ref_off") or load_settings().get("photo_ref_off"):
            return ""
        return str(st.session_state.get("photo_ref_url")
                   or load_settings().get("photo_ref_url")
                   or _repo_photo_ref_url() or "").strip()
    except Exception:
        return ""

def _repo_photo_ref_url():
    """仓库根目录里有 her_photo_ref.jpg 就自动当参考图（不用再手动上传/填链接）。"""
    try:
        cached = st.session_state.get("_ref_auto_url")
        if cached:
            return cached
        if not (GITHUB_TOKEN and GITHUB_REPO):
            return ""
        branch = str(st.session_state.get("_ref_auto_branch") or "")
        if not branch:
            api = f"https://api.github.com/repos/{GITHUB_REPO}"
            h = {"Authorization": f"token {GITHUB_TOKEN}", "Accept": "application/vnd.github.v3+json"}
            branch = str(requests.get(api, headers=h, timeout=10).json().get("default_branch") or "main")
            st.session_state["_ref_auto_branch"] = branch
        url = f"https://raw.githubusercontent.com/{GITHUB_REPO}/{branch}/{PHOTO_REF_NAME}"
        r = requests.get(url, timeout=10)
        if r.status_code == 200 and r.content and len(r.content) > 2000:
            st.session_state["_ref_auto_url"] = url
            return url
    except Exception:
        pass
    return ""

def _photo_ref_direct():
    """开启后她发照片直接用参考图原图（真实，但每次一样），不再现画。"""
    try:
        return bool(st.session_state.get("photo_ref_direct")
                    if "photo_ref_direct" in st.session_state
                    else load_settings().get("photo_ref_direct"))
    except Exception:
        return False

def set_avatar_from_ref_bytes(raw):
    """把参考图裁成头像（人物偏上方取景），设为她的头像。"""
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        w, h = img.size
        side = min(w, h)
        top = int(h * 0.06)
        left = int((w - side) / 2)
        img = img.crop((left, top, left + side, top + side))
        img.thumbnail((160, 160))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=82)
        save_avatar("data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii"))
        return True
    except Exception:
        return False

def _photo_provider_available():
    """有智谱文生图，或者有配置好的参考图（参考图生图不依赖智谱）。"""
    return bool(client_vision) or bool(_photo_ref_url())

def _pollinations_img2img(ref_url, prompt):
    """拿参考图做图生图，尽量保住同一张脸；失败返回 None（交给文生图兜底）。"""
    try:
        u = ("https://image.pollinations.ai/prompt/" + requests.utils.quote(prompt, safe="")
             + "?model=gptimage&width=864&height=1152&nologo=true"
             + f"&seed={random.randint(1, 10 ** 9)}"
             + "&image=" + requests.utils.quote(ref_url.split("?")[0], safe=""))
        r = requests.get(u, timeout=120)
        if r.status_code != 200:
            return None
        if "image" not in str(r.headers.get("Content-Type", "")).lower():
            return None
        if not r.content or len(r.content) < 2000:
            return None
        return r.content
    except Exception:
        return None

def upload_photo_ref_to_github(img_bytes):
    """把参考图存进 GitHub 仓库根目录（借它的 raw 链接给图生图用），返回公开链接。"""
    if not (GITHUB_TOKEN and GITHUB_REPO):
        return None
    try:
        api = f"https://api.github.com/repos/{GITHUB_REPO}"
        h = {"Authorization": f"token {GITHUB_TOKEN}", "Accept": "application/vnd.github.v3+json"}
        info = requests.get(api, headers=h, timeout=20).json()
        branch = str(info.get("default_branch") or "main")
        url = f"{api}/contents/{PHOTO_REF_NAME}"
        res = requests.get(url, headers=h, timeout=20)
        sha = res.json().get("sha") if res.status_code == 200 else None
        payload = {"message": f"Update her reference photo: {get_bj_time().strftime('%Y-%m-%d %H:%M:%S')}",
                   "content": base64.b64encode(img_bytes).decode()}
        if sha:
            payload["sha"] = sha
        put = requests.put(url, headers=h, json=payload, timeout=60)
        if put.status_code not in (200, 201):
            return None
        return f"https://raw.githubusercontent.com/{GITHUB_REPO}/{branch}/{PHOTO_REF_NAME}"
    except Exception:
        return None

def generate_her_photo(hint=""):
    """生成一张“她拍的照片”，返回压缩后的 base64 JPEG；任何一步失败都返回 None。
    优先用参考图做图生图（保住同一张脸，免费、偶尔限流），失败再退回智谱文生图。"""
    if not _photo_provider_available():
        return None
    look = str(st.session_state.get("photo_look") or "").strip() or PHOTO_LOOK
    shot = random.choice(PHOTO_SHOTS)
    scene = _photo_scene_prompt(hint)
    raw = None
    ref_url = _photo_ref_url()
    if ref_url and _photo_ref_direct():
        try:
            _dr = requests.get(ref_url, timeout=30)
            if _dr.status_code == 200 and _dr.content and len(_dr.content) > 2000:
                raw = _dr.content
        except Exception:
            raw = None
    if not raw and ref_url:
        i2i_prompt = (f"参考图是同一个女孩的真实照片。保持她的长相：相同的脸型、五官比例、发色、瞳色和妆容，不要换人。"
                      f"把参考图拍成一张新的真实手机随手拍照片。{PHOTO_STYLE_TEXT}。"
                      f"构图：{shot}。画面：{scene}。{PHOTO_NEG}")
        raw = _pollinations_img2img(ref_url, i2i_prompt)
    if not raw:
        if not client_vision:
            return None
        prompt = f"{look}。{PHOTO_STYLE_TEXT}。构图：{shot}。画面：{scene}。{PHOTO_NEG}"
        try:
            res = client_vision.images.generate(model="cogview-3-flash", prompt=prompt, size="864x1152")
            item = (getattr(res, "data", None) or [None])[0]
            b64 = getattr(item, "b64_json", None) if item is not None else None
            if b64:
                raw = base64.b64decode(b64)
            else:
                url = (getattr(item, "url", "") if item is not None else "") or ""
                if url:
                    raw = requests.get(url, timeout=40).content
        except Exception:
            raw = None
    try:
        if not raw or len(raw) < 2000:
            return None
        img = Image.open(io.BytesIO(raw))
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        img.thumbnail((PHOTO_MAX_SIDE, PHOTO_MAX_SIDE))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=PHOTO_JPEG_QUALITY, optimize=True)
        data = buf.getvalue()
        if len(data) < 800:
            return None
        _keep_photo_file(data)
        return base64.b64encode(data).decode("ascii")
    except Exception:
        return None

def _photo_cooldown_ok(seconds=None):
    try:
        last = float(st.session_state.get("last_photo_ts", 0) or 0)
    except Exception:
        last = 0
    return (time.time() - last) >= (PHOTO_COOLDOWN_SEC if seconds is None else seconds)

def _split_photo_marker(chunks):
    """从她的回复里摘出【照片：画面】标记：返回 (去掉标记后的句子列表, 画面描述或 None)。"""
    desc = None
    clean = []
    for c in chunks or []:
        m = PHOTO_MARKER_RE.search(c or "")
        if m and desc is None:
            desc = m.group(1).strip()
        c2 = PHOTO_MARKER_RE.sub("", c or "").strip()
        if c2:
            clean.append(c2)
    return clean, desc

# ================= 4.3 亲密小动作：她偶尔会突然亲一下、挠你腰、蹭过来 =================
# 不是每次都有：按好感度分档的随机概率 + 冷却时间，避免刷屏
INTIMATE_COOLDOWN_SEC = 480        # 两次之间至少隔 8 分钟
INTIMATE_CHANCE = {0: 0.0, 1: 0.15, 2: 0.30, 3: 0.45}
INTIMATE_ACTIONS = {
    0: [
        "（别过脸去，耳根有点红）",
        "（把你的手轻轻挪开一点）",
    ],
    1: [
        "（伸手替你理了理衣领，动作很轻）",
        "（假装看别处，指尖却悄悄勾住你的袖口）",
        "（把手里的东西往你怀里一塞，别开眼）",
    ],
    2: [
        "（凑近，飞快地在你脸颊上亲了一下）",
        "（手指戳了戳你的腰侧，看你躲不躲）",
        "（把头轻轻靠在你肩上，蹭了蹭）",
        "（伸手捏了捏你的脸，又赶紧收回手）",
        "（从背后抱住你，下巴搁在你肩上）",
    ],
    3: [
        "（忽然凑过来，在你嘴角亲了一下）",
        "（伸手挠你的腰，看你笑着躲）",
        "（拉着你的手，指尖在你掌心轻轻画圈）",
        "（踮起脚，亲了亲你的下巴）",
        "（笑着躲进你怀里，又探出头看你）",
        "（抱住你的腰，把脸埋进去不抬头）",
        "（轻轻咬了咬你的耳朵，很快退开）",
    ],
}

# 🕰️ 撒娇也看场合：聊正事/难过/紧张时不许闹；拌嘴、说不过你的时候可以用“堵嘴吻”
INTIMATE_TEASE_COOLDOWN_SEC = 180      # 堵嘴吻比普通撒娇可以勤一点（3 分钟）
INTIMATE_TEASE_CHANCE = 0.55
INTIMATE_TEASE_ACTIONS = [
    "（说不过你，干脆凑过去堵住你的嘴）",
    "（被你气笑，抬手捂住你的嘴）",
    "（恼羞成怒，凑上去亲了你一下，把你后面的话堵回去）",
    "（伸手捏住你的脸，凑近亲了一口）",
    "（不服气地凑过来亲你，堵住你没说完的话）",
    "（捂住你的嘴，自己先绷不住笑了）",
]
INTIMATE_SERIOUS_WORDS = (
    "上班", "工作", "加班", "面试", "考试", "开会", "老板", "领导", "同事",
    "生病", "发烧", "医院", "吃药", "难受", "难过", "不开心", "委屈", "想哭",
    "吵架", "冷战", "分手", "道歉", "压力", "焦虑", "房租", "工资", "贷款",
    "辞职", "被骂", "挨骂", "正事", "商量", "怎么办", "不舒服", "头疼", "生气",
)
INTIMATE_TEASE_WORDS = (
    "哼", "讨厌", "坏蛋", "欺负", "说不过", "嘴硬", "顶嘴", "抬杠", "欠揍",
    "不理你", "你坏", "过分", "逗我", "笑我",
)

def _intimate_context(texts):
    """看最近几条聊天，判断此刻适不适合撒娇。返回 (ok, tease)。纯函数，方便单独测试。
    ok=False 表示在聊正经事/难过的事，不许闹；tease=True 表示在拌嘴，可以用堵嘴吻。"""
    clean = []
    for t in (texts or []):
        if not t:
            continue
        t = str(t).strip()
        if not t:
            continue
        # 她之前发过的纯动作气泡不算台词，免得把“挠你腰”误判成拌嘴
        if re.fullmatch(r"[（(][^（）()]*[）)]", t):
            continue
        clean.append(t)
    if not clean:
        return True, False
    tail = " ".join(clean[-2:])
    if any(w in tail for w in INTIMATE_SERIOUS_WORDS):
        return False, False
    return True, any(w in " ".join(clean[-4:]) for w in INTIMATE_TEASE_WORDS)

def _intimate_action_for(tier, last_text, reply_text, roll, now_ts, last_ts,
                         pick=0, enabled=True, context_ok=True, tease=False):
    """纯决策函数：返回她这一下要用的小动作，或 None。不依赖 streamlit，方便单独测试。
    context_ok=False 时一律不动；tease=True 时用“堵嘴吻”那一组动作。"""
    if not enabled or not context_ok:
        return None
    try:
        tier = int(tier)
        cooldown = INTIMATE_TEASE_COOLDOWN_SEC if tease else INTIMATE_COOLDOWN_SEC
        if now_ts - float(last_ts or 0) < cooldown:
            return None
    except Exception:
        return None
    if tease:
        if tier < 2:
            return None
        chance, pool_all = INTIMATE_TEASE_CHANCE, INTIMATE_TEASE_ACTIONS
    else:
        chance, pool_all = INTIMATE_CHANCE.get(tier, 0.0), INTIMATE_ACTIONS.get(tier, [])
    if chance <= 0 or roll >= chance:
        return None
    # 这句话里已经有身体动作了，就不叠加，免得同一句里两三个动作
    if re.search(r"[（(][^）)]*(亲|抱|挠|蹭|戳|捏|靠|吻|捂)[^）)]*[）)]", reply_text or ""):
        return None
    pool = [a for a in pool_all if a != last_text]
    if not pool:
        return None
    return pool[int(pick) % len(pool)]

def _maybe_intimate_action(reply_text, recent_texts=None):
    """按好感度、场合、冷却时间随机决定是否追加一个小动作（返回动作文本或 None）。"""
    if not st.session_state.get("intimate_enabled", True):
        return None
    try:
        tier = affection_tier(st.session_state.get("affection", load_affection()))
        ok, tease = _intimate_context(recent_texts or [])
        return _intimate_action_for(
            tier,
            str(st.session_state.get("last_intimate_text", "") or ""),
            reply_text or "",
            random.random(),
            time.time(),
            st.session_state.get("last_intimate_ts", 0) or 0,
            pick=random.randint(0, 10000),
            enabled=True,
            context_ok=ok,
            tease=tease,
        )
    except Exception:
        return None

# ================= 5. 语音生成函数 =================
def generate_audio_base64(text, voice_id, custom_rate=None, custom_pitch=None):
    if edge_tts is None:
        return None, 0
    if not st.session_state.get("voice_enabled", True):
        return None, 0

    clean_text = re.sub(r'[\(（].*?[\)）]', '', text).strip()
    clean_text = re.sub(r'[\(（].*', '', clean_text).strip()
    clean_text = re.sub(r'\[.*?\]', '', clean_text).strip()
    clean_text = re.sub(r'[\U00010000-\U0010ffff]', '', clean_text).strip()
    clean_text = re.sub(r'^[，。……、,.\s]+', '', clean_text).strip()
    
    if len(clean_text) < 4 or all(c in "，。？！,.?!" for c in clean_text): 
        return None, 0
    
    clean_text = clean_text.replace("。", "……").replace(".", "……")
    
    actual_voice = voice_id
    if "_low" in voice_id:
        actual_voice = voice_id.replace("_low", "")
        custom_rate = "-15%"
        custom_pitch = "-20Hz"
    elif "_high" in voice_id:
        actual_voice = voice_id.replace("_high", "")
        custom_rate = "+5%"
        custom_pitch = "+15Hz"
        
    rate = custom_rate if custom_rate else "-15%"
    pitch = custom_pitch if custom_pitch else "-8Hz"
    
    if not custom_rate and not custom_pitch:
        if any(word in clean_text for word in ["哼", "生气", "不理你", "讨厌"]):
            rate = "-5%"; pitch = "-3Hz"
        elif any(word in clean_text for word in ["委屈", "想哭", "呜呜", "叹气", "哎"]):
            rate = "-20%"; pitch = "-15Hz"
    
    async def _generate():
        communicate = edge_tts.Communicate(clean_text, actual_voice, rate=rate, pitch=pitch)
        await communicate.save("temp_voice.mp3")
    
    try:
        asyncio.run(_generate())
        with open("temp_voice.mp3", "rb") as f: audio_bytes = f.read()
        if len(audio_bytes) < 1500: return None, 0 
        return base64.b64encode(audio_bytes).decode(), max(1, len(clean_text) // 3)
    except Exception: return None, 0

# ================= 5.9 访问密码（v31）：公开链接也能锁住 =================
# 优先级：环境变量/Secrets 的 APP_PASSWORD > settings.json 里的 access_password > 内置默认值
ACCESS_PASSWORD_ENV = (os.getenv("APP_PASSWORD", "") or _get_secret("APP_PASSWORD") or "").strip()
DEFAULT_ACCESS_PASSWORD = "Jingqiu@2024"
_AUTH_SALT = "situ-jingqiu-access-v31"
AUTH_MAX_TRIES = 5      # 连续输错几次就暂时锁一下，防暴力试密码
AUTH_LOCK_SEC = 30

def current_access_password():
    """当前生效的访问密码。"""
    pw = ACCESS_PASSWORD_ENV
    if not pw:
        try:
            pw = str(load_settings().get("access_password", "") or "").strip()
        except Exception:
            pw = ""
    return pw or DEFAULT_ACCESS_PASSWORD

def auth_token(pw):
    """把密码换成短令牌放进网址，用于「记住这台设备」，URL 里不出现明文密码。"""
    return hashlib.sha256((_AUTH_SALT + "|" + str(pw)).encode("utf-8")).hexdigest()[:20]

def _qp_get(key):
    try:
        v = st.query_params.get(key)
        if isinstance(v, (list, tuple)):
            v = v[0] if v else ""
        return str(v or "")
    except Exception:
        return ""

def _qp_set(key, value):
    try:
        st.query_params[key] = str(value)
    except Exception:
        pass

def _qp_del(key):
    try:
        if key in st.query_params:
            del st.query_params[key]
    except Exception:
        pass

def _login_css():
    st.markdown("""
<style>
    #MainMenu, footer, header { visibility: hidden; }
    [data-testid="stHeader"] { display: none !important; }
    .stApp {
        background: linear-gradient(160deg, #e0c3fc 0%, #c9b6f7 40%, #8ec5fc 100%) !important;
        background-repeat: no-repeat !important; background-size: 100% 100% !important;
    }
    .lock-title { text-align:center; font-size:1.55rem; font-weight:700; color:#4b3b6b;
                  letter-spacing:.06em; margin: 13vh 0 6px 0; }
    .lock-sub { text-align:center; font-size:.85rem; color:#6b5b8a; margin-bottom:14px; }
    [data-testid="stForm"] { background: rgba(255,255,255,.55);
        border: 1px solid rgba(255,255,255,.72); border-radius: 18px;
        padding: 16px 14px 6px 14px; box-shadow: 0 10px 30px rgba(90,70,140,.12); }
</style>
""", unsafe_allow_html=True)

def require_access():
    """没通过密码就不往下执行——挡在加载人设、聊天记录、调用 API 之前。"""
    pw = current_access_password()
    if not pw:
        return
    tok = auth_token(pw)
    if st.session_state.get("access_ok"):
        return
    if _qp_get("k") and _qp_get("k") == tok:
        st.session_state.access_ok = True
        return

    _login_css()
    _tries = int(st.session_state.get("access_tries", 0) or 0)
    _lock_until = float(st.session_state.get("access_lock_until", 0) or 0)
    _now = time.time()
    if _tries >= AUTH_MAX_TRIES and _now < _lock_until:
        st.warning(f"输错太多次啦，{int(_lock_until - _now) + 1} 秒后再试……")
        st.stop()

    _, _mid, _ = st.columns([1, 2.4, 1])
    with _mid:
        st.markdown('<div class="lock-title">🔐 司徒静秋</div>', unsafe_allow_html=True)
        st.markdown('<div class="lock-sub">这里只属于我们两个人……请输入访问密码</div>', unsafe_allow_html=True)
        with st.form("access_form", clear_on_submit=True):
            _pw = st.text_input("访问密码", type="password", placeholder="输入密码",
                                label_visibility="collapsed")
            _remember = st.checkbox("在这台设备上记住我", value=True)
            _go = st.form_submit_button("进 入", width="stretch")
        if _go:
            if _pw.strip() == pw:
                st.session_state.access_ok = True
                st.session_state.access_tries = 0
                st.session_state.access_lock_until = 0
                if _remember:
                    _qp_set("k", tok)
                st.rerun()
            else:
                _bad = _tries + 1
                st.session_state.access_tries = _bad
                if _bad >= AUTH_MAX_TRIES:
                    st.session_state.access_tries = 0
                    st.session_state.access_lock_until = time.time() + AUTH_LOCK_SEC
                    st.error(f"密码不对，已经错 {AUTH_MAX_TRIES} 次了，先歇 {AUTH_LOCK_SEC} 秒……")
                else:
                    st.error(f"密码不对哦……还可以再试 {AUTH_MAX_TRIES - _bad} 次")
    st.stop()

# ================= 6. 页面初始化与UI注入 =================
st.set_page_config(page_title="专属恋人", page_icon="📖", layout="centered")

# 🔐 v31 访问密码：没解锁之前，页面连一条聊天记录都不加载
require_access()

# ================= 6.1 启动自检：缺什么当场说清楚，而不是等点到功能才崩 =================
def startup_issues():
    issues = []
    if edge_tts is None:
        issues.append("缺少依赖 **edge-tts** → 语音功能已停用，文字聊天照常。修复：requirements.txt 里加一行 `edge-tts`。")
    if client_vision is None:
        issues.append("未配置 **ZHIPU_API_KEY** → “发照片给她看 / 她发照片给你”已停用，其余功能正常。")
    if bool(GITHUB_TOKEN) != bool(GITHUB_REPO):
        issues.append("**GITHUB_TOKEN** 与 **GITHUB_REPO** 要成对配置，现在只设了一个 → 云备份不可用。")
    try:
        with open(".write_probe", "w", encoding="utf-8") as f:
            f.write("ok")
        os.remove(".write_probe")
    except Exception:
        issues.append("**当前目录不可写** → 人设、记忆、设置都存不下来，刷新就会回到初始状态。")
    return issues

_STARTUP_ISSUES = startup_issues()
if _STARTUP_ISSUES:
    with st.expander(f"⚠️ 启动自检发现 {len(_STARTUP_ISSUES)} 个问题（点开看）", expanded=True):
        for _i, _item in enumerate(_STARTUP_ISSUES, 1):
            st.warning(f"{_i}. {_item}")

st.markdown("""
<style>
    /* 告诉浏览器：这是浅色页面，别用"强制深色/自动暗色"改造它（手机上文字发白常见元凶） */
    :root, html, body, .stApp { color-scheme: light only !important; }
    #MainMenu {visibility: hidden;} footer {visibility: hidden;} header {visibility: hidden;}
    .stApp {
        background: linear-gradient(160deg, #e0c3fc 0%, #c9b6f7 40%, #8ec5fc 100%) !important;
        background-repeat: no-repeat !important;
        background-size: 100% 100% !important;
        background-attachment: scroll !important;
        min-height: 100vh !important;
    }
    [data-testid="stAppViewContainer"], [data-testid="stHeader"], [data-testid="stBottom"] {
        background: transparent !important;
    }
    /* ===== 微信式一左一右对话：她在左（白气泡），你在右（绿气泡） =====
       整行透明，把「内容区」做成气泡，头像留在气泡外面（不用 backdrop-filter，手机也不发虚） */
    [data-testid="stChatMessage"] {
        background-color: transparent !important;
        border: none !important;
        border-radius: 0 !important;
        box-shadow: none !important;
        padding: 2px 4px !important;
        margin-bottom: 4px !important;
        gap: 10px !important;
        align-items: flex-start !important;
        width: 100% !important;
        opacity: 1 !important;
        filter: none !important;
        -webkit-filter: none !important;
        mix-blend-mode: normal !important;
        backdrop-filter: none !important;
        -webkit-backdrop-filter: none !important;
        color: #33333d !important;
    }
    /* 头像：微信式圆角方块 */
    [data-testid="stChatMessage"] img[data-testid="stChatMessageAvatarImage"] {
        width: 40px !important;
        height: 40px !important;
        border-radius: 8px !important;
        object-fit: cover !important;
        box-shadow: 0 1px 3px rgba(90, 70, 140, 0.18) !important;
    }
    /* 头像：emoji（未上传照片时）和默认图标头像也统一成微信式 40px 圆角方块 */
    [data-testid="stChatMessage"] > div:first-child[aria-hidden="true"] {
        width: 40px !important;
        height: 40px !important;
        font-size: 22px !important;
        line-height: 1 !important;
        border-radius: 8px !important;
        flex-shrink: 0 !important;
        box-shadow: 0 1px 3px rgba(90, 70, 140, 0.18) !important;
    }
    [data-testid="stChatMessageAvatarUser"],
    [data-testid="stChatMessageAvatarAssistant"] {
        width: 40px !important;
        height: 40px !important;
        border-radius: 8px !important;
    }
    /* 气泡本体：内容区自适应宽度，最多占 74%，不再整行铺满 */
    [data-testid="stChatMessage"] [data-testid="stChatMessageContent"] {
        flex: 0 1 auto !important;
        width: fit-content !important;
        max-width: 74% !important;
        min-width: 0 !important;
        margin: 0 !important;
        padding: 9px 13px !important;
        border-radius: 10px !important;
        position: relative !important;
        background-color: #ffffff !important;
        border: 1px solid rgba(120, 100, 170, 0.14) !important;
        box-shadow: 0 1px 2px rgba(80, 60, 130, 0.07) !important;
        text-align: left !important;
        overflow-wrap: anywhere !important;
        word-break: break-word !important;
    }
    /* 气泡里的大图不要撑破气泡：手机上跟着气泡一起缩小 */
    [data-testid="stChatMessage"] [data-testid="stChatMessageContent"] img {
        max-width: 100% !important;
        height: auto !important;
    }
    /* 她的气泡（左）：小尖角指向左边头像 */
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageContent"][aria-label="Chat message from assistant"]) [data-testid="stChatMessageContent"]::before {
        content: "" !important;
        position: absolute !important;
        left: -6px !important;
        top: 13px !important;
        width: 0 !important;
        height: 0 !important;
        border: 6px solid transparent !important;
        border-right-color: #ffffff !important;
        border-left-width: 0 !important;
    }
    /* 宝宝的消息（右）：整行倒过来 → 头像在右、气泡靠右 */
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageContent"][aria-label="Chat message from user"]) {
        flex-direction: row-reverse !important;
    }
    /* 宝宝的气泡：微信绿 */
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageContent"][aria-label="Chat message from user"]) [data-testid="stChatMessageContent"] {
        background-color: #95ec69 !important;
        border-color: #86d95e !important;
        box-shadow: 0 1px 2px rgba(60, 110, 30, 0.10) !important;
    }
    /* 宝宝气泡的尖角指向右侧头像 */
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageContent"][aria-label="Chat message from user"]) [data-testid="stChatMessageContent"]::before {
        content: "" !important;
        position: absolute !important;
        right: -6px !important;
        left: auto !important;
        top: 13px !important;
        width: 0 !important;
        height: 0 !important;
        border: 6px solid transparent !important;
        border-left-color: #95ec69 !important;
        border-right-width: 0 !important;
    }
    /* 彻底清掉任何"半透明叠加"：聊天区所有元素强制不透明（手机/浏览器把祖先层叠成半透明时，文字会整体发灰） */
    [data-testid="stAppViewContainer"] *:not(.avatar-stage):not(.avatar-stage *),
    [data-testid="stAppViewContainer"] *:not(.avatar-stage):not(.avatar-stage *)::before,
    [data-testid="stAppViewContainer"] *:not(.avatar-stage):not(.avatar-stage *)::after {
        opacity: 1 !important;
        filter: none !important;
        -webkit-filter: none !important;
        backdrop-filter: none !important;
        -webkit-backdrop-filter: none !important;
        mix-blend-mode: normal !important;
        forced-color-adjust: none !important;
        -webkit-forced-color-adjust: none !important;
    }
    /* 锁定正文字色，防止被主题/浏览器改成浅色而"消失" */
    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li,
    [data-testid="stChatMessage"] span,
    [data-testid="stChatMessage"] div[data-testid="stMarkdownContainer"] {
        color: #33333d !important;
        opacity: 1 !important;
    }
    /* 宝宝绿气泡里的字调成深墨绿，像微信一样对比更清楚 */
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageContent"][aria-label="Chat message from user"]) p,
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageContent"][aria-label="Chat message from user"]) li,
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageContent"][aria-label="Chat message from user"]) span,
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageContent"][aria-label="Chat message from user"]) div[data-testid="stMarkdownContainer"] {
        color: #1b2b12 !important;
    }
    /* 她气泡里的时间小字用温和的灰紫色 */
    [data-testid="stChatMessage"] [data-testid="stCaptionContainer"],
    [data-testid="stChatMessage"] [data-testid="stCaptionContainer"] p {
        color: #8a7fa8 !important;
        opacity: 1 !important;
    }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageContent"][aria-label="Chat message from user"]) [data-testid="stCaptionContainer"],
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageContent"][aria-label="Chat message from user"]) [data-testid="stCaptionContainer"] p {
        color: rgba(27, 43, 18, 0.55) !important;
    }
    [data-testid="stChatInput"] {
        background-color: #ffffff !important;
        border: 2px solid #e0c3fc !important;
        border-radius: 20px !important;
    }
    /* ===== v29 简化版：去掉右侧滚动条，页面更干净 ===== */
    html, body, .stApp, [data-testid="stAppViewContainer"], #stMain, section.main {
        scrollbar-width: none !important;
        -ms-overflow-style: none !important;
    }
    *::-webkit-scrollbar,
    html::-webkit-scrollbar,
    body::-webkit-scrollbar,
    .stApp::-webkit-scrollbar,
    [data-testid="stAppViewContainer"]::-webkit-scrollbar,
    #stMain::-webkit-scrollbar {
        width: 0 !important;
        height: 0 !important;
        display: none !important;
        background: transparent !important;
    }
    [data-testid="stHeader"] { display: none !important; }
    [data-testid="stMainBlockContainer"] {
        max-width: 780px !important;
        padding-top: 1.1rem !important;
        padding-bottom: 7.2rem !important;
        padding-left: 1rem !important;
        padding-right: 1rem !important;
    }
    /* ===== v34 顶部 3D 虚拟形象：夏柠柒（红果漫剧 3D CG 形象），常驻、呼吸、眨眼、说话浮动、3D 倾斜 ===== */
    /* 让包住形象卡的元素容器负责吸顶：sticky 必须作用在横跨整页的父块上，
       否则滚动出 stMarkdown 自身高度后卡片就会跟着滚走 */
    [data-testid="stElementContainer"]:has(.avatar-stage) {
        position: sticky;
        top: 8px;
        z-index: 40;
    }
    .avatar-stage {
        --rx: 0deg;
        --ry: 0deg;
        position: relative;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 16px;
        background:
            radial-gradient(120% 170% at 88% 8%, rgba(255, 172, 232, .32) 0%, rgba(255, 172, 232, 0) 46%),
            linear-gradient(135deg, #241a3d 0%, #3a285c 50%, #5b3679 100%);
        border: 1px solid rgba(255, 255, 255, .26);
        border-radius: 24px;
        padding: 16px 18px;
        margin: 0 0 8px 0;
        box-shadow: 0 14px 36px rgba(42, 22, 78, .36), inset 0 1px 0 rgba(255, 255, 255, .22);
        overflow: hidden;
        perspective: 900px;
        transition: padding .22s ease, border-radius .22s ease, box-shadow .22s ease, gap .22s ease;
    }
    .avatar-stage::before {
        content: "";
        position: absolute; inset: -40% -10% auto auto; width: 70%; height: 160%;
        background: radial-gradient(closest-side, rgba(255, 150, 224, .18), rgba(255, 150, 224, 0) 70%);
        pointer-events: none; z-index: 0;
    }
    .stage-info { position: relative; z-index: 2; flex: 1 1 auto; min-width: 0; }
    .stage-name-row { display: flex; align-items: center; flex-wrap: wrap; gap: 6px; }
    .stage-name { font-size: 20px; font-weight: 700; color: #fff; line-height: 1.2; letter-spacing: .5px; text-shadow: 0 2px 10px rgba(0, 0, 0, .3); }
    .stage-ver { font-size: 10px; font-weight: 500; color: #f3e9ff; background: rgba(255, 255, 255, .14); border: 1px solid rgba(255, 255, 255, .2); padding: 1px 6px; border-radius: 6px; }
    .stage-live { display: inline-flex; align-items: center; gap: 4px; font-size: 11px; color: #f6ebff; background: rgba(255, 255, 255, .13); padding: 2px 8px; border-radius: 999px; }
    .live-dot { width: 6px; height: 6px; border-radius: 50%; background: #ffb1e0; display: inline-block; animation: livePulse 2.4s ease-out infinite; }
    .avatar-stage.talking .live-dot { background: #ffd166; animation-duration: 1.1s; }
    .avatar-stage.talking .stage-live { color: #ffe3a6; }
    .stage-sub { font-size: 13px; color: #f4dcff; margin-top: 8px; line-height: 1.45; }
    .stage-meta { font-size: 12px; color: rgba(240, 228, 255, .78); margin-top: 3px; line-height: 1.45; }
    .stage-quote { font-size: 13px; color: #ffe7f6; margin-top: 8px; line-height: 1.55; font-style: italic; max-width: 22em; }
    .stage-model { display: inline-flex; align-items: center; gap: 5px; margin-top: 10px; padding: 3px 9px; border-radius: 999px; font-size: 11px; color: #ffe9f8; background: linear-gradient(135deg, rgba(255, 140, 220, .26), rgba(170, 130, 255, .22)); border: 1px solid rgba(255, 255, 255, .26); }
    .stage-model b { font-size: 10px; letter-spacing: .5px; padding: 1px 4px; border-radius: 4px; background: #ffd7f2; color: #5b2b74; }
    .stage-visual { position: relative; flex: 0 0 152px; width: 152px; display: flex; flex-direction: column; align-items: center; z-index: 1; perspective: 800px; }
    .stage-halo { position: absolute; left: 50%; top: 46%; width: 236px; height: 236px; transform: translate(-50%, -50%); background: radial-gradient(closest-side, rgba(255, 200, 245, .55), rgba(186, 140, 255, .25) 55%, rgba(186, 140, 255, 0) 72%); z-index: 0; pointer-events: none; animation: haloBreath 5.2s ease-in-out infinite; }
    .stage-floor { position: absolute; left: 50%; bottom: -12px; width: 140px; height: 24px; transform: translateX(-50%); background: radial-gradient(closest-side, rgba(255, 160, 230, .4), rgba(255, 160, 230, 0) 75%); z-index: 0; pointer-events: none; }
    .stage-figure { position: relative; width: 152px; aspect-ratio: 3 / 4; z-index: 1; transform-style: preserve-3d; }
    .stage-tilt { position: absolute; inset: 0; transform-style: preserve-3d; transform: rotateX(var(--rx)) rotateY(var(--ry)); transition: transform .18s ease-out; }
    .stage-breathe { position: absolute; inset: 0; transform-origin: 50% 100%; animation: stageBreathe 4.8s ease-in-out infinite; }
    .stage-fallback { position: absolute; inset: 0; border-radius: 20px; background: linear-gradient(160deg, #3a2a5c 0%, #221733 100%); display: flex; align-items: center; justify-content: center; font-size: 54px; overflow: hidden; }
    .stage-img { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; object-position: 50% 18%; border-radius: 20px; border: 2px solid rgba(255, 255, 255, .72); box-shadow: 0 14px 30px rgba(10, 4, 26, .55), 0 0 22px rgba(255, 170, 235, .22); user-select: none; -webkit-user-drag: none; transition: opacity .35s ease; z-index: 2; opacity: 1; }
    .stage-img.broken { display: none; }
    /* 眨眼：4 帧短动画（睁 → 微闭 → 半闭 → 闭），由 JS 随机触发，节奏更接近真人；帧瞬间切换不拖影 */
    .stage-quarter, .stage-half, .stage-closed { z-index: 3; opacity: 0; pointer-events: none; transition: none; }
    .stage-figure.blink-quarter .stage-quarter { opacity: 1; }
    .stage-figure.blink-half .stage-half { opacity: 1; }
    .stage-figure.blink-closed .stage-closed { opacity: 1; }
    .avatar-stage.talking .stage-breathe { animation: stageTalk 1.05s ease-in-out infinite; }
    .avatar-stage.talking .stage-halo { animation: haloTalk 1.05s ease-in-out infinite; }
    .stage-bubble { position: absolute; right: -10px; top: -8px; z-index: 4; display: flex; align-items: center; gap: 3px; padding: 6px 8px; border-radius: 12px 12px 12px 4px; background: #fff; box-shadow: 0 3px 10px rgba(80, 50, 130, .2); opacity: 0; transform: translateY(4px) scale(.9); transition: opacity .2s ease, transform .2s ease; pointer-events: none; }
    .stage-bubble i { width: 4px; height: 4px; border-radius: 50%; background: #a984e0; display: block; animation: dotBounce 1s infinite ease-in-out; }
    .stage-bubble i:nth-child(2) { animation-delay: .15s; }
    .stage-bubble i:nth-child(3) { animation-delay: .3s; }
    .avatar-stage.talking .stage-bubble { opacity: 1; transform: translateY(0) scale(1); }
    .talk-bars { display: flex; align-items: flex-end; justify-content: center; gap: 3px; height: 14px; margin-top: 6px; opacity: 0; transition: opacity .2s ease; }
    .talk-bars i { width: 3px; height: 4px; border-radius: 2px; background: #b58ce8; display: block; }
    .avatar-stage.talking .talk-bars { opacity: 1; }
    .avatar-stage.talking .talk-bars i { animation: barDance .75s ease-in-out infinite; }
    .talk-bars i:nth-child(2) { animation-delay: .12s !important; }
    .talk-bars i:nth-child(3) { animation-delay: .24s !important; }
    .talk-bars i:nth-child(4) { animation-delay: .36s !important; }
    /* 滚动后收成小条常驻，不挡聊天 */
    .avatar-stage.compact { padding: 7px 12px; border-radius: 17px; gap: 10px; box-shadow: 0 6px 18px rgba(42, 22, 78, .3); background: linear-gradient(135deg, rgba(36, 26, 61, .96) 0%, rgba(91, 54, 121, .96) 100%); }
    .avatar-stage.compact .stage-sub,
    .avatar-stage.compact .stage-meta,
    .avatar-stage.compact .stage-quote,
    .avatar-stage.compact .stage-model,
    .avatar-stage.compact .talk-bars { display: none; }
    .avatar-stage.compact .stage-name { font-size: 16px; }
    .avatar-stage.compact .stage-live { font-size: 10px; padding: 2px 7px; }
    .avatar-stage.compact .stage-visual { flex-basis: 48px; width: 48px; }
    .avatar-stage.compact .stage-figure { width: 48px; }
    .avatar-stage.compact .stage-img { border-radius: 11px; border-width: 1px; box-shadow: 0 3px 8px rgba(10, 4, 26, .4); }
    .avatar-stage.compact .stage-halo { width: 76px; height: 76px; }
    .avatar-stage.compact .stage-floor { display: none; }
    .avatar-stage.compact .stage-tilt { transform: none; }
    .avatar-stage.compact .stage-bubble { right: -4px; top: -6px; padding: 4px 6px; }
    .avatar-stage.compact .stage-fallback { font-size: 26px; border-radius: 11px; }
    @keyframes stageBreathe { 0%, 100% { transform: translateY(0) scale(1); } 50% { transform: translateY(-2px) scale(1.012); } }
    @keyframes stageTalk { 0%, 100% { transform: translateY(0) scale(1.008) rotate(-0.4deg); } 50% { transform: translateY(-4px) scale(1.018) rotate(0.5deg); } }
    @keyframes haloBreath { 0%, 100% { opacity: .72; transform: translate(-50%, -50%) scale(.96); } 50% { opacity: 1; transform: translate(-50%, -50%) scale(1.03); } }
    @keyframes haloTalk { 0%, 100% { opacity: .9; transform: translate(-50%, -50%) scale(.98); } 50% { opacity: 1; transform: translate(-50%, -50%) scale(1.06); } }
    @keyframes livePulse { 0% { box-shadow: 0 0 0 0 rgba(255, 177, 224, .5); } 70% { box-shadow: 0 0 0 5px rgba(255, 177, 224, 0); } 100% { box-shadow: 0 0 0 0 rgba(255, 177, 224, 0); } }
    @keyframes dotBounce { 0%, 60%, 100% { opacity: .35; transform: translateY(0); } 30% { opacity: 1; transform: translateY(-2px); } }
    @keyframes barDance { 0%, 100% { height: 4px; } 50% { height: 12px; } }
    @media (max-width: 480px) {
        .avatar-stage { padding: 12px; gap: 10px; border-radius: 20px; }
        .stage-name { font-size: 19px; }
        .stage-sub { font-size: 12px; margin-top: 6px; }
        .stage-meta { font-size: 11px; }
        .stage-quote { font-size: 12px; margin-top: 6px; }
        .stage-model { margin-top: 8px; font-size: 10px; }
        .stage-visual { flex-basis: 118px; width: 118px; }
        .stage-figure { width: 118px; }
        .stage-img { border-radius: 16px; object-position: 50% 16%; }
        .stage-halo { width: 170px; height: 170px; }
        .stage-fallback { font-size: 40px; }
        .avatar-stage.compact { padding: 6px 10px; }
        .avatar-stage.compact .stage-visual { flex-basis: 44px; width: 44px; }
        .avatar-stage.compact .stage-figure { width: 44px; }
    }
    /* 日期分隔线，替代每条消息上面的时间小字 */
    .day-sep {
        display: flex;
        align-items: center;
        gap: 10px;
        color: #8a7fa8;
        font-size: 11px;
        margin: 10px 4px 2px 4px;
    }
    .day-sep::before, .day-sep::after {
        content: "";
        flex: 1;
        height: 1px;
        background: rgba(120, 100, 170, 0.18);
    }
    /* 设置面板：收成一颗小胶囊，不抢聊天区的戏 */
    [data-testid="stExpander"] { margin-bottom: 4px !important; }
    [data-testid="stExpander"] details {
        border: none !important;
        background: transparent !important;
    }
    [data-testid="stExpander"] summary {
        background: rgba(255, 255, 255, 0.55) !important;
        border: 1px solid rgba(255, 255, 255, 0.6) !important;
        border-radius: 14px !important;
        padding: 6px 12px !important;
        min-height: 0 !important;
        font-size: 13px !important;
        color: #5b4b86 !important;
        box-shadow: none !important;
    }
    [data-testid="stExpander"] summary:hover { background: rgba(255, 255, 255, 0.8) !important; }
    [data-testid="stExpander"] summary svg { width: 16px !important; height: 16px !important; }
    /* 撤回按钮弱化成小字，别每条消息都跳出来抢镜 */
    [data-testid="stChatMessage"] button {
        font-size: 11px !important;
        padding: 0 4px !important;
        min-height: 0 !important;
        height: auto !important;
        opacity: 0.55;
        border: none !important;
        background: transparent !important;
        color: #6d6388 !important;
    }
    [data-testid="stChatMessage"] button:hover { opacity: 1; }
    [data-testid="stChatMessage"] { margin-bottom: 2px !important; }
</style>
""", unsafe_allow_html=True)

st.html("""
<script>
    window.addEventListener('beforeunload', function (e) {
        var confirmationMessage = '⚠️ 记忆已实时存盘！建议定期下载备份哦。';
        (e || window.event).returnValue = confirmationMessage;
        return confirmationMessage;
    });
</script>
""", unsafe_allow_javascript=True)

_SAVED = load_settings()

if "voice_enabled" not in st.session_state:
    st.session_state.voice_enabled = bool(_SAVED.get("voice_enabled", True))
if "disable_auto" not in st.session_state:
    st.session_state.disable_auto = bool(_SAVED.get("disable_auto", False))
if "event_enabled" not in st.session_state:
    st.session_state.event_enabled = bool(_SAVED.get("event_enabled", True))
if "event_context_fit" not in st.session_state:
    st.session_state.event_context_fit = bool(_SAVED.get("event_context_fit", True))
if "photo_enabled" not in st.session_state:
    st.session_state.photo_enabled = bool(_SAVED.get("photo_enabled", True))
if "photo_look" not in st.session_state:
    st.session_state.photo_look = str(_SAVED.get("photo_look", "") or PHOTO_LOOK)
if "photo_ref_url" not in st.session_state:
    st.session_state.photo_ref_url = str(_SAVED.get("photo_ref_url", "") or "")
if "photo_ref_direct" not in st.session_state:
    st.session_state.photo_ref_direct = bool(_SAVED.get("photo_ref_direct", False))
if "photo_ref_off" not in st.session_state:
    st.session_state.photo_ref_off = bool(_SAVED.get("photo_ref_off", False))
if "last_photo_ts" not in st.session_state:
    st.session_state.last_photo_ts = 0
if "intimate_enabled" not in st.session_state:
    st.session_state.intimate_enabled = bool(_SAVED.get("intimate_enabled", True))
if "memory_audit_enabled" not in st.session_state:
    st.session_state.memory_audit_enabled = bool(_SAVED.get("memory_audit_enabled", True))
if "last_intimate_ts" not in st.session_state:
    st.session_state.last_intimate_ts = 0
if "last_intimate_text" not in st.session_state:
    st.session_state.last_intimate_text = ""
if "event_check_pending" not in st.session_state:
    st.session_state.event_check_pending = False
if "last_event" not in st.session_state:
    st.session_state.last_event = None

disable_auto = st.session_state.disable_auto

# ☁️ 云端容器重启后本地文件会回到默认值：每个新会话只在本地为空时检查一次 GitHub 最新备份
if "cloud_auto_restore_checked" not in st.session_state:
    st.session_state.cloud_auto_restore_checked = True
    try:
        auto_restore_from_cloud()
    except Exception:
        pass

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "system", "content": load_profile()}] + load_memory()
    if len(st.session_state.messages) == 1: 
        hour = get_bj_time().hour
        if 5 <= hour < 11:
            st.session_state.messages.append({"role": "assistant", "content": "（微微一笑）早安……\n今天也要顺心如意呀~"})
        elif 11 <= hour < 13:
            st.session_state.messages.append({"role": "assistant", "content": "（抬头看你）中午好……\n吃饭了没呀~"})
        elif 13 <= hour < 18:
            st.session_state.messages.append({"role": "assistant", "content": "（放下手里的书）下午好……\n忙完了吗~"})
        elif 18 <= hour < 23:
            st.session_state.messages.append({"role": "assistant", "content": "（望向你）晚上好……\n今天过得怎么样呀~"})
        else:
            st.session_state.messages.append({"role": "assistant", "content": "（轻轻放下书）夜深了……\n宝宝，该歇息了。"})
            
if "last_interaction" not in st.session_state: st.session_state.last_interaction = time.time() 
if "proactive_busy" not in st.session_state: st.session_state.proactive_busy = False
if "affection" not in st.session_state: st.session_state.affection = load_affection()
if "playing_game" not in st.session_state: st.session_state.playing_game = False 
if "user_msg_count" not in st.session_state: st.session_state.user_msg_count = 0 
if "history_page" not in st.session_state: st.session_state.history_page = 0

# 🌟 启动时按今天的聊天记录重建“她问过的问题”，页面一打开就知道哪些话不能再问
if "asked_rebuilt" not in st.session_state:
    try:
        _rebuild_asked_questions(st.session_state.messages)
    except Exception:
        pass
    st.session_state.asked_rebuilt = True

# ===== v34 顶部 3D 虚拟形象：夏柠柒（红果漫剧 3D CG 形象），常驻、呼吸、眨眼、说话浮动、3D 倾斜 =====
import html as _html

current_bj_time = get_bj_time().strftime("%m月%d日 %H:%M")
current_city = load_city() if load_city() else "未设置"

aff = st.session_state.affection
if aff >= 80:
    status_text = "💖 情意绵绵"
    _stage_quote = "今天也想多看你一眼……"
elif aff >= 50:
    status_text = "❤️ 温婉相伴"
    _stage_quote = "你来了，我就安心了……"
elif aff >= 30:
    status_text = "💛 略有疏离"
    _stage_quote = "哼，还记得回来呀……"
else:
    status_text = "💔 缘尽于此"
    _stage_quote = "……你还知道来找我。"

_asset_v = "35"
_stage_html = f"""
<div class="avatar-stage" aria-label="司徒静秋的3D虚拟形象">
  <div class="stage-info">
    <div class="stage-name-row">
      <span class="stage-name">司徒静秋</span>
      <span class="stage-ver">🎨 v{_asset_v}</span>
      <span class="stage-live"><i class="live-dot"></i><span class="stage-live-text">在线</span></span>
    </div>
    <div class="stage-sub">{status_text} · ❤️ {aff}/100</div>
    <div class="stage-meta">📍{_html.escape(current_city)} · 🕒 {current_bj_time}</div>
    <div class="stage-quote">“{_stage_quote}”</div>
    <div class="stage-model"><b>3D</b> 夏柠柒 · 红果漫剧形象</div>
  </div>
  <div class="stage-visual">
    <div class="stage-halo"></div>
    <div class="stage-figure">
      <div class="stage-tilt">
        <div class="stage-breathe">
          <div class="stage-fallback"><span>👩</span></div>
          <img class="stage-img" src="app/static/avatar_3d.jpg?v={_asset_v}" alt="司徒静秋3D虚拟形象（夏柠柒）" draggable="false">
          <img class="stage-img stage-quarter" src="app/static/avatar_3d_quarter.jpg?v={_asset_v}" alt="" aria-hidden="true" draggable="false">
          <img class="stage-img stage-half" src="app/static/avatar_3d_half.jpg?v={_asset_v}" alt="" aria-hidden="true" draggable="false">
          <img class="stage-img stage-closed" src="app/static/avatar_3d_closed.jpg?v={_asset_v}" alt="" aria-hidden="true" draggable="false">
        </div>
      </div>
      <div class="stage-bubble" aria-hidden="true"><i></i><i></i><i></i></div>
    </div>
    <div class="talk-bars" aria-hidden="true"><i></i><i></i><i></i><i></i></div>
    <div class="stage-floor"></div>
  </div>
</div>
"""
st.markdown(_stage_html, unsafe_allow_html=True)

_AVATAR_JS = r"""
<script>
(function () {
  var A = window.__SJQ_AVATAR__ || (window.__SJQ_AVATAR__ = { timer: 0, scrollBound: false, pointerBound: false, lastSig: null, assistUntil: 0, compact: false, raf: 0 });
  function audioPlaying() {
    var audios = document.querySelectorAll('audio');
    for (var i = 0; i < audios.length; i++) {
      var a = audios[i];
      if (!a.paused && !a.ended && a.currentTime > 0.01) return true;
    }
    return false;
  }
  function assistantSig() {
    var msgs = document.querySelectorAll('[data-testid="stChatMessage"]');
    var last = '';
    for (var i = 0; i < msgs.length; i++) {
      var c = msgs[i].querySelector('[data-testid="stChatMessageContent"]');
      if (c && c.getAttribute('aria-label') === 'Chat message from assistant') {
        last = String(c.innerText || '').replace(/\s+/g, ' ').trim().slice(0, 80);
      }
    }
    return msgs.length + '|' + last;
  }
  function currentScroll() {
    var t = window.scrollY || document.documentElement.scrollTop || 0;
    var main = document.getElementById('stMain');
    if (main && main.scrollTop > t) t = main.scrollTop;
    var se = document.scrollingElement;
    if (se && se.scrollTop > t) t = se.scrollTop;
    return t;
  }
  function resetTilt(stage) {
    stage.style.setProperty('--rx', '0deg');
    stage.style.setProperty('--ry', '0deg');
  }
  if (!A.pointerBound) {
    A.pointerBound = true;
    document.addEventListener('pointermove', function (ev) {
      if (ev.pointerType === 'touch') return;
      var stage = ev.target && ev.target.closest ? ev.target.closest('.avatar-stage') : null;
      if (!stage) return;
      if (stage.classList.contains('compact')) { resetTilt(stage); return; }
      var fig = stage.querySelector('.stage-figure');
      if (!fig) return;
      var r = fig.getBoundingClientRect();
      if (!r.width || !r.height) return;
      var px = Math.max(-1, Math.min(1, (ev.clientX - (r.left + r.width / 2)) / (r.width / 2)));
      var py = Math.max(-1, Math.min(1, (ev.clientY - (r.top + r.height / 2)) / (r.height / 2)));
      stage.style.setProperty('--ry', (px * 11).toFixed(2) + 'deg');
      stage.style.setProperty('--rx', (-py * 8).toFixed(2) + 'deg');
    }, { passive: true });
    document.addEventListener('pointerout', function (ev) {
      var stage = ev.target && ev.target.closest ? ev.target.closest('.avatar-stage') : null;
      if (!stage) return;
      if (ev.relatedTarget && stage.contains(ev.relatedTarget)) return;
      resetTilt(stage);
    }, { passive: true });
  }
  function tick() {
    var stages = document.querySelectorAll('.avatar-stage');
    if (!stages.length) return;
    var sig = assistantSig();
    if (A.lastSig === null || A.lastSig === undefined) {
      A.lastSig = sig;
    } else if (sig !== A.lastSig) {
      A.lastSig = sig;
      A.assistUntil = Date.now() + 2600;
    }
    var speaking = audioPlaying() || Date.now() < A.assistUntil;
    var top = currentScroll();
    if (A.compact && top < 40) A.compact = false;
    else if (!A.compact && top > 96) A.compact = true;
    for (var i = 0; i < stages.length; i++) {
      var el = stages[i];
      el.classList.toggle('talking', speaking);
      el.classList.toggle('compact', A.compact);
      if (A.compact) resetTilt(el);
      var lt = el.querySelector('.stage-live-text');
      if (lt) {
        var want = speaking ? '说话中' : '在线';
        if (lt.textContent !== want) lt.textContent = want;
      }
      var imgs = el.querySelectorAll('.stage-img');
      for (var k = 0; k < imgs.length; k++) {
        if (imgs[k].complete && imgs[k].naturalWidth === 0) imgs[k].classList.add('broken');
      }
    }
  }
  function runBlink() {
    var fig = document.querySelector('.stage-figure');
    if (!fig) return;
    fig.classList.add('blink-quarter');
    setTimeout(function () { fig.classList.remove('blink-quarter'); fig.classList.add('blink-half'); }, 45);
    setTimeout(function () { fig.classList.remove('blink-half'); fig.classList.add('blink-closed'); }, 90);
    setTimeout(function () { fig.classList.remove('blink-closed'); fig.classList.add('blink-half'); }, 150);
    setTimeout(function () { fig.classList.remove('blink-half'); fig.classList.add('blink-quarter'); }, 195);
    setTimeout(function () { fig.classList.remove('blink-quarter'); }, 240);
  }
  function scheduleBlink() {
    if (A.blinkTimer) return;
    var wait = 2200 + Math.random() * 3400;
    A.blinkTimer = setTimeout(function () {
      A.blinkTimer = 0;
      var calm = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      if (!document.hidden && !calm) {
        runBlink();
        if (Math.random() < 0.18) setTimeout(runBlink, 210);
      }
      scheduleBlink();
    }, wait);
  }
  if (!A.timer) A.timer = setInterval(tick, 160);
  scheduleBlink();
  if (!A.scrollBound) {
    A.scrollBound = true;
    var onScroll = function () {
      if (A.raf) return;
      A.raf = requestAnimationFrame(function () { A.raf = 0; tick(); });
    };
    window.addEventListener('scroll', onScroll, { passive: true });
    document.addEventListener('scroll', onScroll, true);
  }
  tick();
})();
</script>
"""
st.html(_AVATAR_JS, unsafe_allow_javascript=True)


if st.session_state.pop("cloud_auto_restored", False):
    st.success("☁️ 云端存档已自动恢复：长期记忆、聊天记录、好感度都从 GitHub 备份找回来了。")

_restore_notice = st.session_state.pop("restore_notice", None)
if _restore_notice:
    st.success(_restore_notice)

# 🎬 好感度剧情事件：升档必弹一次里程碑；同档跟着用户消息按概率随机（提示走 toast，不占页面）
check_events()

# ================= 7. 侧边面板 =================
with st.expander("⚙️ 设置与记忆"):
    st.write("### 🔐 访问密码与每日额度")
    _pw_src = "环境变量/Secrets（APP_PASSWORD）" if ACCESS_PASSWORD_ENV else "settings.json（下面可以直接改）"
    st.caption(f"当前密码来源：{_pw_src}　·　{quota_summary_text()}")
    with st.form("access_quota_form"):
        _qc1, _qc2 = st.columns(2)
        with _qc1:
            _new_msg_cap = st.number_input("每天最多聊几句（0=不限）", min_value=0, max_value=2000,
                                           value=int(daily_msg_cap()), step=5)
        with _qc2:
            _new_pro_cap = st.number_input("她每天最多主动几次（0=不限）", min_value=0, max_value=200,
                                           value=int(proactive_daily_cap()), step=1)
        _new_pw = st.text_input("新的访问密码（留空=不改）", type="password",
                                placeholder="至少 4 位，改完下次打开就要用它")
        if st.form_submit_button("保存额度 / 密码", width="stretch"):
            _kw = {"daily_msg_cap": int(_new_msg_cap), "proactive_daily_cap": int(_new_pro_cap)}
            _pw_err = ""
            if _new_pw.strip():
                if len(_new_pw.strip()) < 4:
                    _pw_err = "密码至少要 4 位"
                else:
                    _kw["access_password"] = _new_pw.strip()
            save_settings(**_kw)
            if _pw_err:
                st.error(_pw_err)
            else:
                if _kw.get("access_password"):
                    if ACCESS_PASSWORD_ENV:
                        st.warning("环境变量/Secrets 里的 APP_PASSWORD 优先级更高，这里改的密码不会生效。")
                    else:
                        _qp_set("k", auth_token(_kw["access_password"]))
                st.success("已保存")
                time.sleep(0.4)
                st.rerun()
    if st.button("🚪 退出登录（这台设备）", width="stretch"):
        st.session_state.access_ok = False
        _qp_del("k")
        st.rerun()

    st.write("### 📖 她的私人日记")
    _diary_text = load_or_generate_diary()
    # 日记是多段的，用 markdown 硬换行保住分段（否则会挤成一坨）
    st.info(_diary_text.replace("\n", "  \n"))
    
    if st.button("🔄 强制重写今天的日记"):
        for _diary_path in (DIARY_FILE, DIARY_META_FILE):
            if os.path.exists(_diary_path):
                os.remove(_diary_path)
        st.rerun()
        
    st.write("---")
    
    st.write("### 🎬 好感度剧情事件")
    event_now = st.toggle("好感度变化时随机触发剧情", value=st.session_state.event_enabled)
    if event_now != st.session_state.event_enabled:
        st.session_state.event_enabled = event_now
        save_settings(event_enabled=event_now)

    fit_now = st.toggle("让剧情贴合当前对话（每次触发多调用一次模型）", value=st.session_state.event_context_fit)
    if fit_now != st.session_state.event_context_fit:
        st.session_state.event_context_fit = fit_now
        save_settings(event_context_fit=fit_now)

    _ev_tier = affection_tier(st.session_state.affection)
    _ev_state = load_event_state()
    _ev_pool = EVENT_POOLS.get(_ev_tier, [])
    _ev_used = len([e for e in _ev_pool if e["id"] in (_ev_state.get("triggered") or [])])
    st.caption(
        f"当前档位：{EVENT_TIER_NAMES[_ev_tier]} · 母本已演 {_ev_used}/{len(_ev_pool)}"
        f" · 冷却 {EVENT_COOLDOWN_SEC // 60} 分钟 · 每天最多 {EVENT_DAILY_CAP} 次 · 母本演完后自动即兴生成新剧情"
    )
    if st.button("🎲 立即触发一次剧情（测试）", width="stretch"):
        if check_events(force=True):
            time.sleep(0.3)
            st.rerun()
        else:
            st.toast("这个档位暂时没有可触发的事件", icon="🎬")

    _ev_hist = (_ev_state.get("history") or [])[-3:][::-1]
    if _ev_hist:
        st.caption("最近剧情：" + "　｜　".join(f"{h['time'][5:]} {h['title']}" for h in _ev_hist))
    else:
        st.caption("还没有触发过剧情…… 多陪她说说话吧。")

    st.write("---")

    st.write("### 📷 她会发照片")
    photo_now = st.toggle("允许她发照片（免费：智谱 CogView 文生图 / 参考图生图）",
                          value=st.session_state.photo_enabled)
    if photo_now != st.session_state.photo_enabled:
        st.session_state.photo_enabled = photo_now
        save_settings(photo_enabled=photo_now)
    if not _photo_provider_available():
        st.caption("⚠️ 未配置 ZHIPU_API_KEY，也没有参考图 → 拍不了照片（配好任意一个就自动可用）")
    else:
        _ref_on = "参考图固定长相已开启" if _photo_ref_url() else "纯文字生成"
        st.caption(f"想看她的照片：直接说「发张照片 / 自拍 / 让我看看你」，或输入 `/发照片`。"
                   f"生成要 5~15 秒；当前模式：{_ref_on}。")
        if st.button("📸 让她现在拍一张（测试）", width="stretch"):
            if _photo_cooldown_ok(3):
                with st.spinner("（举起手机，找角度……）"):
                    _test_photo = generate_her_photo()
                if _test_photo:
                    st.image(base64.b64decode(_test_photo), width=260)
                    st.toast("📸 生成成功！", icon="📸")
                else:
                    st.error("生成失败：检查 ZHIPU_API_KEY / 参考图链接是否可用 / 网络是否通 / 免费额度是否用完")
            else:
                st.toast("刚拍过一张，先歇一会儿……", icon="📷")

    _look_now = str(st.session_state.get("photo_look") or PHOTO_LOOK)
    _look_new = st.text_area("她的照片形象设定（长相 / 发型 / 穿搭 / 风格）",
                             value=_look_now, height=110,
                             help="她之后每张照片都按这段描述来，越具体越稳定。改完点“保存形象设定”。")
    _lc1, _lc2 = st.columns(2)
    with _lc1:
        if st.button("保存形象设定", width="stretch"):
            _look_save = _look_new.strip() or PHOTO_LOOK
            st.session_state.photo_look = _look_save
            save_settings(photo_look=_look_save)
            st.success("形象已保存，下一张照片就按这个来")
    with _lc2:
        if st.button("恢复默认形象", width="stretch"):
            st.session_state.photo_look = PHOTO_LOOK
            save_settings(photo_look=PHOTO_LOOK)
            st.success("已恢复默认形象（紫色长发、白花黑蕾丝发饰、黑白蕾丝裙）")

    _ref_up = st.file_uploader("她的参考图（固定长相用：上传那张「长这样」的图）",
                               type=["jpg", "jpeg", "png"], key="photo_ref_upload")
    if _ref_up is not None:
        _ru1, _ru2 = st.columns(2)
        with _ru1:
            if st.button("存到 GitHub 固定长相", width="stretch"):
                if not (GITHUB_TOKEN and GITHUB_REPO):
                    st.error("需要配置 GITHUB_TOKEN / GITHUB_REPO 才能托管参考图")
                else:
                    with st.spinner("正在上传参考图到 GitHub……"):
                        _rurl = upload_photo_ref_to_github(_ref_up.getvalue())
                    if _rurl:
                        st.session_state.photo_ref_url = _rurl
                        save_settings(photo_ref_url=_rurl)
                        st.success("参考图已启用：之后每张照片都会尽量保持这张脸")
                    else:
                        st.error("上传失败：检查 GITHUB_TOKEN 是否有该仓库的 contents 写权限")
        with _ru2:
            if client_vision and st.button("只生成文字设定", width="stretch"):
                with st.spinner("正在看这张图……"):
                    try:
                        _ri = Image.open(_ref_up)
                        _ri.thumbnail((800, 800))
                        if _ri.mode in ("RGBA", "P"):
                            _ri = _ri.convert("RGB")
                        _rb = io.BytesIO()
                        _ri.save(_rb, format="JPEG", quality=85)
                        _rb64 = base64.b64encode(_rb.getvalue()).decode()
                        _rr = client_vision.chat.completions.create(
                            model="glm-4v-flash",
                            messages=[{"role": "user", "content": [
                                {"type": "text", "text": (
                                    "请客观描述图中女孩的长相与穿搭，写成一段可直接用作AI绘图提示词的中文描述："
                                    "发型发色与发型细节、脸型五官、妆容、发饰、服装款式与配色、整体风格。"
                                    "只输出这一段描述，60~90字，不要评价，不要出现“照片”“图片”字样。")},
                                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_rb64}"}}
                            ]}],
                            temperature=0.3)
                        _rdesc = (_rr.choices[0].message.content or "").strip()
                        if _rdesc:
                            st.session_state.photo_look = _rdesc
                            save_settings(photo_look=_rdesc)
                            st.success("形象设定已按参考图更新，下一张照片就生效")
                            st.rerun()
                        else:
                            st.warning("没认出什么，换张脸更清晰的图试试")
                    except Exception as _e:
                        st.error(f"识别失败：{_e}")

    if st.button("设成她的头像（真实照片）", width="stretch"):
            if set_avatar_from_ref_bytes(_ref_up.getvalue()):
                st.success("她的头像已换成这张照片")
                time.sleep(0.4)
                st.rerun()
            else:
                st.error("换头像失败，换张图试试")

    _ref_now = _photo_ref_url()
    if _ref_now:
        _src = "仓库里的 her_photo_ref.jpg（自动识别）" if _ref_now == _repo_photo_ref_url() else "你上传的参考图"
        st.caption(f"✅ 参考图固定长相：已开启 · 来源：{_src}")
        _pd_now = _photo_ref_direct()
        _pd_new = st.toggle("发照片直接用这张原图（真，但每次一样）", value=_pd_now)
        if _pd_new != _pd_now:
            st.session_state.photo_ref_direct = _pd_new
            save_settings(photo_ref_direct=_pd_new)
        if st.button("关闭参考图（回到纯文字生成）", width="stretch"):
            st.session_state.photo_ref_off = True
            st.session_state.photo_ref_url = ""
            save_settings(photo_ref_off=True, photo_ref_url="")
            st.success("已关闭参考图")
    elif _repo_photo_ref_url():
        st.caption("仓库里已经识别到 her_photo_ref.jpg，但参考图当前处于关闭状态。")
        if st.button("重新启用参考图", width="stretch"):
            st.session_state.photo_ref_off = False
            save_settings(photo_ref_off=False)
            st.rerun()
    else:
        st.caption("💡 想让她长得和参考图一样：把 her_photo_ref.jpg 传到仓库根目录"
                   "（Add file → Upload files），刷新后会自动识别并开启；"
                   "也可以在下面上传后点「存到 GitHub 固定长相」。"
                   "（仓库要是 Public 的，参考图链接才能被图生图读到）")

    st.write("---")

    st.write("**💋 亲密小动作**")
    _int_now = st.toggle("让她偶尔主动亲亲／挠挠（随机发生，不刷屏）",
                         value=st.session_state.intimate_enabled)
    if _int_now != st.session_state.intimate_enabled:
        st.session_state.intimate_enabled = _int_now
        save_settings(intimate_enabled=_int_now)
    st.caption("热恋期约 45% 的回复后会来一下（亲脸、挠腰、靠肩），最少隔 8 分钟；"
               "**会看场合**：聊正事 / 你难过时她绝不会闹；拌嘴、你说不过她的时候，"
               "她会恼羞成怒地凑过来“堵嘴吻”把你话堵回去。")

    st.write("---")

    st.write("**🧭 今日状态（自动维护，专治重复提问）**")
    _sc_now = load_scene_state()
    if _sc_now.get("scene"):
        st.caption(f"当前场景：{_sc_now['scene']}")
    if _sc_now.get("done"):
        st.caption("已经聊定：" + "；".join(_sc_now["done"]))
    _aq_now = load_asked_questions()
    if _aq_now:
        st.caption("今天已经问过（她不会再问）：" + "、".join(_aq_now[-5:]))
    else:
        st.caption("今天还没问过什么，可以放心让她找话题。")

    st.write("---")

    st.write("**🎙️ 语音控制台**")
    voice_now = st.toggle("开启语音（关闭后秒回不卡顿）", value=st.session_state.voice_enabled)
    if voice_now != st.session_state.voice_enabled:
        st.session_state.voice_enabled = voice_now
        save_settings(voice_enabled=voice_now)
    
    if st.session_state.voice_enabled:
        voice_options = {"温柔知性 (晓晓)": "zh-CN-XiaoxiaoNeural", "傲娇少女 (晓伊)": "zh-CN-XiaoyiNeural", "成熟御姐 (晓晓·低音版)": "zh-CN-XiaoxiaoNeural_low", "甜妹软萌 (晓伊·高音版)": "zh-CN-XiaoyiNeural_high"}
        current_voice = load_voice()
        if current_voice not in voice_options.values(): current_voice = "zh-CN-XiaoxiaoNeural"
        current_voice_name = next((k for k, v in voice_options.items() if v == current_voice), "温柔知性 (晓晓)")
        selected_voice_name = st.selectbox("选择她的声音", list(voice_options.keys()), index=list(voice_options.keys()).index(current_voice_name))
        selected_voice_id = voice_options[selected_voice_name]
        if st.button("保存声音"): save_voice(selected_voice_id); st.success("已更换！")
    
    st.write("---")
    
    st.write("### 📜 历史聊天记录回看")
    chat_history = st.session_state.messages[1:]
    total_msgs = len(chat_history)
    page_size = 20
    total_pages = max(1, (total_msgs + page_size - 1) // page_size)
    
    if st.session_state.history_page >= total_pages: st.session_state.history_page = total_pages - 1
    if st.session_state.history_page < 0: st.session_state.history_page = 0
        
    col_h1, col_h2, col_h3 = st.columns([1, 2, 1])
    with col_h1:
        if st.button("⬅️ 上一页") and st.session_state.history_page > 0:
            st.session_state.history_page -= 1
            st.rerun()
    with col_h2:
        st.write(f"<div style='text-align: center;'>第 {st.session_state.history_page + 1} / {total_pages} 页</div>", unsafe_allow_html=True)
    with col_h3:
        if st.button("下一页 ➡️") and st.session_state.history_page < total_pages - 1:
            st.session_state.history_page += 1
            st.rerun()
            
    start_idx = st.session_state.history_page * page_size
    end_idx = start_idx + page_size
    page_msgs = chat_history[start_idx:end_idx]
    
    history_container = st.container(height=300)
    with history_container:
        for msg in page_msgs:
            role = msg["role"]
            content = msg["content"]
            with st.chat_message(role):
                st.markdown(content)
    st.write("---")
    
    st.write("**📦 核心：记忆安全**")
    if st.button("☁️ 一键备份到云端 (GitHub)", width="stretch", type="secondary"):
        if auto_cloud_backup(st.session_state.messages):
            save_memory_cloud_count(0)  # 手动备份成功 → 重新计数
        
    last_chat_time = st.session_state.messages[-1].get("time", "未知") if len(st.session_state.messages) > 1 else "暂无"
    last_chat_text = st.session_state.messages[-1]["content"] if len(st.session_state.messages) > 1 else "暂无"
    
    _backup_payload = build_full_backup(st.session_state.messages)
    _backup_payload["last_chat_time"] = last_chat_time
    _backup_payload["last_chat_text"] = last_chat_text
    backup_data = json.dumps(_backup_payload, ensure_ascii=False, indent=2)
    st.caption(f"备份包含：人设、聊天、好感度、剧情进度、全部设置、声音、城市、两个头像、日记（约 {len(backup_data) / 1024:.0f} KB）")

    current_time = get_bj_time().strftime("%m%d_%H%M")
    st.download_button(label="⬇️ 下载完整备份到本地", data=backup_data, file_name=f"yuan_backup_{current_time}.json", mime="application/json", width="stretch")

    _last_err = st.session_state.get("last_chat_error")
    if _last_err:
        st.caption(f"⚠️ 最近一次聊天接口异常（记忆更新失败会记录在这里）：{_last_err}")

    st.write("---")
    st.write("**💾 自动存档（每 5 分钟自动存，最多留 12 份）**")
    _snaps = list_autosaves()
    if st.button("💾 立即存一份快照", width="stretch"):
        _snap_path = auto_save_snapshot(force=True)
        if _snap_path:
            st.success(f"已存档：{os.path.basename(_snap_path)}")
            time.sleep(0.8)
            st.rerun()
        else:
            st.error("存档失败：请检查当前目录是否可写")
    if _snaps:
        _snap_labels = [f"{_t}　·　{_n} 条消息　·　好感度 {_a}" for (_p, _t, _n, _a) in _snaps]
        _snap_sel = st.selectbox("选择要回滚到的存档（最新的在最上面）", _snap_labels, key="autosave_pick")
        if st.button("⏪ 恢复选中的存档", width="stretch"):
            _snap_idx = _snap_labels.index(_snap_sel)
            if restore_autosave(_snaps[_snap_idx][0]):
                st.success("已回滚到该存档！")
                time.sleep(1)
                st.rerun()
            else:
                st.error("恢复失败：存档文件可能已损坏")
    else:
        st.caption("还没有存档，随便聊几句，她就会自动帮你存第一份。")

    st.write("---")
    _mem_entries = parse_memory_entries(load_profile())
    st.caption(f"🧠 长期记忆：{len(_mem_entries)}/{MEMORY_MAX_ENTRIES} 条（满了会自动把早期记忆合并压缩，不删细节）")

    # ↩️ 撤回时顺手清理了哪些记忆，这里给个交代（宝宝可以自己核对）
    _last_forget = st.session_state.get("last_forget_report") or {}
    if _last_forget:
        _forget_bits = []
        if _last_forget.get("entries"):
            _forget_bits.append(f"{len(_last_forget['entries'])} 条长期记忆")
        if _last_forget.get("asked"):
            _forget_bits.append(f"{len(_last_forget['asked'])} 个问过的问题")
        if _last_forget.get("scene"):
            _forget_bits.append("场景记忆")
        if _forget_bits:
            st.caption("↩️ 上次撤回时，顺手清理了：" + "、".join(_forget_bits) + "。")
            with st.expander("看看具体清理了什么"):
                for _e in (_last_forget.get("entries") or []):
                    st.caption(f"- 记忆：{_e}")
                for _q in (_last_forget.get("asked") or []):
                    st.caption(f"- 问题：{_q}")
                if _last_forget.get("scene"):
                    st.caption("- 场景：已作废")

    # 🧠 长期记忆逐条管理：哪条记错了、不想让她记住，点 🗑 就能删
    if _mem_entries:
        with st.expander(f"🧠 管理长期记忆（{len(_mem_entries)} 条，可逐条删）"):
            st.caption("觉得哪条记错了 / 不想让她记住，点后面的 🗑 就能删掉。")
            for _mi, _me in enumerate(_mem_entries):
                _mc1, _mc2 = st.columns([0.88, 0.12])
                _mc1.markdown(f"- {_me}")
                if _mc2.button("🗑", key=f"mem_del_{_mi}", help="删掉这条记忆"):
                    _core = load_profile().split("【长期记忆】", 1)[0].strip()
                    _np = build_profile(_core, [x for x in _mem_entries if x != _me])
                    with open(PROFILE_FILE, "w", encoding="utf-8") as f:
                        f.write(_np)
                    st.session_state.messages[0]["content"] = _np
                    note_memory_updated(st.session_state.messages)
                    st.toast("🧠 已删掉这条记忆", icon="🧠")
                    time.sleep(0.4)
                    st.rerun()
    if GITHUB_TOKEN and GITHUB_REPO:
        _cloud_n = load_memory_cloud_count()
        _cloud_ts, _cloud_ok = load_memory_cloud_status()
        if _cloud_ts and _cloud_ok is not None:
            _cloud_state = "成功" if _cloud_ok else "失败，下条记忆更新时会自动重试"
            st.caption(f"☁️ 记忆云备份：已累计 {_cloud_n}/{MEMORY_CLOUD_EVERY} 条更新，每满 {MEMORY_CLOUD_EVERY} 条自动备份一次"
                       f" ｜ 上次自动备份：{_cloud_ts}（{_cloud_state}）")
        else:
            st.caption(f"☁️ 记忆云备份：已累计 {_cloud_n}/{MEMORY_CLOUD_EVERY} 条更新，每满 {MEMORY_CLOUD_EVERY} 条自动备份一次 ｜ 还没自动备份过")
    else:
        st.caption("☁️ 记忆云备份：未配置 GITHUB_TOKEN / GITHUB_REPO，暂不能自动备份")
    # 🧠 记忆校准：对照聊天记录做“提炼 + 纠错”——删掉没依据的、补上漏掉的
    _audit_now = st.toggle("每次记忆更新时，自动对照聊天记录校准（删掉没依据的、补上漏掉的）",
                           value=st.session_state.memory_audit_enabled)
    if _audit_now != st.session_state.memory_audit_enabled:
        st.session_state.memory_audit_enabled = _audit_now
        save_settings(memory_audit_enabled=_audit_now)
    _audit_last = load_memory_audit_report()
    if _audit_last:
        if _audit_last.get("error"):
            st.caption(f"🧠 上次校准：{_audit_last.get('time', '')} · {_audit_last['error']}")
        else:
            _audit_bits = []
            if _audit_last.get("dropped"):
                _audit_bits.append(f"删了 {len(_audit_last['dropped'])} 条没依据的")
            if _audit_last.get("rewritten"):
                _audit_bits.append(f"更正 {len(_audit_last['rewritten'])} 条记错的")
            if _audit_last.get("added"):
                _audit_bits.append(f"补了 {len(_audit_last['added'])} 条漏掉的")
            st.caption(f"🧠 上次校准：{_audit_last.get('time', '')} · 现在共 {_audit_last.get('kept', len(_mem_entries))} 条"
                       + ("（" + "、".join(_audit_bits) + "）" if _audit_bits else "（核对过，无需修改）"))
    if _audit_last and (_audit_last.get("dropped") or _audit_last.get("rewritten") or _audit_last.get("added")):
        with st.expander("🔍 看看上次校准具体改了什么"):
            for _d in (_audit_last.get("dropped") or []):
                st.caption(f"- 删掉：{_d.get('entry', '')}（{_d.get('reason', '')}）")
            for _r in (_audit_last.get("rewritten") or []):
                st.caption(f"- 更正：{_r.get('old', '')} → {_r.get('new', '')}")
            for _a in (_audit_last.get("added") or []):
                st.caption(f"- 补上：{_a}")
    if st.button("🧠 立即对照聊天记录校准记忆", width="stretch"):
        with st.spinner("正在对照聊天记录核对记忆…"):
            _audit_rep = audit_memory_with_chat()
        if _audit_rep.get("error"):
            st.warning(_audit_rep["error"])
        elif _audit_rep.get("changed"):
            note_memory_updated(st.session_state.messages)
            _audit_bits = []
            if _audit_rep.get("dropped"):
                _audit_bits.append(f"删了 {len(_audit_rep['dropped'])} 条没依据的")
            if _audit_rep.get("rewritten"):
                _audit_bits.append(f"更正了 {len(_audit_rep['rewritten'])} 条记错的")
            if _audit_rep.get("added"):
                _audit_bits.append(f"补了 {len(_audit_rep['added'])} 条漏掉的")
            st.success("🧠 记忆已校准：" + "、".join(_audit_bits))
        else:
            st.info("这次核对下来，记忆和聊天记录都对得上，没有要改的。")
        time.sleep(1.0)
        st.rerun()
    if st.button("🧠 立即压缩早期记忆（合并重复，保留最近）", width="stretch"):
        _new_profile, _changed = compress_memory_if_needed(load_profile(), force=True)
        if _changed:
            with open(PROFILE_FILE, "w", encoding="utf-8") as f: f.write(_new_profile)
            st.session_state.messages[0]["content"] = _new_profile
            note_memory_updated(st.session_state.messages)
            st.success(f"记忆已压缩：{len(_mem_entries)} 条 → {len(parse_memory_entries(_new_profile))} 条")
            time.sleep(0.8)
            st.rerun()
        else:
            st.info("暂时不需要压缩（记忆还不够多，或这次压缩请求失败了——记忆原样保留）。")

    st.write("---")
    
    st.write("### 🖼️ 图片上传中心")
    st.caption("想让她看视频：把抖音 / 快手 / 小红书 / B站 / YouTube 的分享链接当消息发给她就行（会读标题、简介和封面）。")
    col_av1, col_av2 = st.columns(2)
    with col_av1:
        avatar_image = st.file_uploader("她的头像", type=["jpg", "jpeg", "png"], key="ai_avatar_upload")
        if avatar_image is not None:
            save_avatar(f"data:image/png;base64,{base64.b64encode(avatar_image.getvalue()).decode('utf-8')}")
            st.success("她的头像已更新！")
            time.sleep(0.5)
            st.rerun()
    with col_av2:
        user_avatar_image = st.file_uploader("你的头像", type=["jpg", "jpeg", "png"], key="user_avatar_upload")
        if user_avatar_image is not None:
            save_user_avatar(f"data:image/png;base64,{base64.b64encode(user_avatar_image.getvalue()).decode('utf-8')}")
            st.success("你的头像已更新！")
            time.sleep(0.5)
            st.rerun()
            
    st.write("**📎 怎么发图片 / 视频给她**")
    st.caption("现在不用在这里传图了：**在下方聊天输入框点回形针 📎，可以选 1~3 张图片，和文字一起发出去**"
               "（比如「你看这个，像不像我们上次去的地方」——她会结合你的话理解你发图想干嘛）。"
               "视频：把分享链接直接粘进输入框，后面可以再跟一句话说明你想让她看什么。")

    st.write("---")
    st.write("**☁️ 天气设置**")
    user_city_input = st.text_input("输入你的城市（如：广州、北京）", value=load_city())
    if st.button("保存城市"): save_city(user_city_input); st.success("城市已保存！")

    st.write("---")
    st.write("**🎧 沉浸模式**")
    disable_auto_now = st.toggle("开启后暂停自动刷新", value=st.session_state.disable_auto)
    if disable_auto_now != st.session_state.disable_auto:
        st.session_state.disable_auto = disable_auto_now
        save_settings(disable_auto=disable_auto_now)
    disable_auto = st.session_state.disable_auto
    
    st.write("---")
    
    # 📤 上传备份后：自动检测 → 恢复 → 自动同步 GitHub 云端 → 刷新页面（v29）
    if "memory_restore_nonce" not in st.session_state:
        st.session_state["memory_restore_nonce"] = "a"
    _restore_upload_key = "memory_restore_upload_" + str(st.session_state["memory_restore_nonce"])
    uploaded_file = st.file_uploader("上传 json 备份文件，恢复记忆与全部设置（上传后自动同步云端）", type=["json"], key=_restore_upload_key)
    if uploaded_file is not None:
        try:
            _restore_data = json.load(uploaded_file)
        except Exception:
            _restore_data = None
            st.error("文件格式错误：不是有效的 JSON 备份")
        if _restore_data is not None:
            _ok, _restore_msg = apply_full_backup(_restore_data)
            if _ok:
                _sync_note = ""
                if GITHUB_TOKEN and GITHUB_REPO:
                    with st.spinner("已恢复，正在把这份记忆同步到 GitHub 云端备份…"):
                        try:
                            _upload_synced = auto_cloud_backup(st.session_state.messages, silent=True, force=True)
                        except Exception:
                            _upload_synced = False
                    if _upload_synced:
                        try:
                            save_memory_cloud_count(0)
                            save_memory_cloud_status(True)
                        except Exception:
                            pass
                        _sync_note = " ☁️ 已自动同步到 GitHub 云端备份"
                    else:
                        _sync_note = "（自动同步到 GitHub 失败，可稍后点“一键备份到云端”）"
                else:
                    _sync_note = "（未配置 GitHub 备份，仅本机生效）"
                # 换 key 重置上传控件，避免 rerun 后把同一个文件再恢复一遍
                st.session_state["memory_restore_nonce"] = str(uuid.uuid4())[:8]
                st.session_state["restore_notice"] = _restore_msg + "！" + _sync_note
                st.rerun()
            else:
                st.error(_restore_msg)

    st.write("---")
    _archived = archived_count()
    if _archived:
        st.caption(f"📦 另有 {_archived} 条极早期记忆备份在 memory_archive.txt（压缩一直失败、且超过 {MEMORY_HARD_MAX} 条时才会用到）")
    current_profile_text = load_profile()
    new_profile_text = st.text_area("当前人设 (修改后点击保存)", value=current_profile_text, height=350, key="profile_editor")
    if st.button("保存设定"):
        with open(PROFILE_FILE, "w", encoding="utf-8") as f: f.write(new_profile_text)
        st.session_state.messages[0]["content"] = new_profile_text
        st.success("设定已保存！")
        
    if st.button("🧹 清空所有记忆（分手）"):
        # 清空前先强制存一份快照，万一手滑还能从自动存档里捞回来
        try:
            auto_save_snapshot(force=True)
        except Exception:
            pass
        st.session_state.messages = [{"role": "system", "content": current_profile_text}]
        save_memory([]); st.session_state.affection = 50; save_affection(50)
        st.session_state.event_check_pending = False
        st.session_state.last_event = None
        st.session_state.last_photo_ts = 0
        # 她拍过的照片也一起清掉（聊天记录已经清了，别在硬盘上留一堆）
        try:
            if os.path.isdir(PHOTO_DIR):
                for _pf in os.listdir(PHOTO_DIR):
                    try:
                        os.remove(os.path.join(PHOTO_DIR, _pf))
                    except Exception:
                        pass
        except Exception:
            pass
        for _reset_path in (DIARY_FILE, DIARY_META_FILE):
            if os.path.exists(_reset_path):
                os.remove(_reset_path)
        # 剧情进度重置为“当前档位”，而不是删掉文件：
        # 删掉的话 last_tier 会回到 -1，清空后立刻被判定成升档，弹一段莫名其妙的里程碑剧情
        save_event_state({"last_tier": affection_tier(50), "triggered": [], "last_trigger_ts": 0,
                          "day": get_bj_time().strftime("%Y-%m-%d"), "count_today": 0, "history": []})
        # 场景状态和“今天问过的问题”也一并清掉，不然她还会带着旧场景；
        # 注意必须放在 save_memory 之后——save_memory 会顺手重建一份空清单
        for _reset_path in (SCENE_FILE, ASKED_Q_FILE):
            if os.path.exists(_reset_path):
                os.remove(_reset_path)
        st.rerun()

# ================= 8. 聊天与智能感知核心 =================
# ================= 4.5 视频分享：让她“看”宝宝发来的视频（读标题/简介/封面） =================
VIDEO_PLATFORM_WORDS = [
    ("douyin", "抖音"), ("iesdouyin", "抖音"), ("amemv", "抖音"),
    ("huoshan", "抖音火山版"),
    ("kuaishou", "快手"), ("gifshow", "快手"), ("chenzhongtech", "快手"),
    ("xiaohongshu", "小红书"), ("xhslink", "小红书"),
    ("bilibili", "B站"), ("b23.tv", "B站"),
    ("youtube", "YouTube"), ("youtu.be", "YouTube"),
    ("weibo", "微博"), ("t.cn", "微博"),
    ("ixigua", "西瓜视频"), ("haokan", "好看视频"), ("quanmin", "全民小视频"),
    ("weishi", "微视"), ("channels.weixin", "视频号"), ("finder.video.qq", "视频号"),
    ("pipix", "皮皮虾"), ("izuiyou", "最右"), ("miaopai", "秒拍"), ("meipai", "美拍"),
    ("youku", "优酷"), ("v.qq.com", "腾讯视频"), ("iqiyi", "爱奇艺"), ("sohu", "搜狐视频"),
]
VIDEO_URL_RE = re.compile(r'https?://[^\s，。！？、）)】\]"\'<>]+')
VIDEO_UA = ("Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15 "
            "(KHTML, like Gecko) Version/17.0 Mobile/15E148 Safari/604.1")
WECHAT_UA = ("Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15 "
             "(KHTML, like Gecko) Mobile/15E148 MicroMessenger/8.0.44(0x18002c2c) "
             "NetType/WIFI Language/zh_CN")


def _video_platform_name(url):
    low = (url or "").lower()
    for key, name in VIDEO_PLATFORM_WORDS:
        if key in low:
            return name
    return "视频"


def _html_unescape(text):
    return (text.replace("&amp;", "&").replace("&quot;", '"')
                .replace("&#39;", "'").replace("&lt;", "<").replace("&gt;", ">"))


def _html_meta(html_text):
    """从网页 HTML 里抠 og:title / og:description / og:image（两种属性顺序都兼容）。"""
    def pick(names):
        for prop in names:
            for pat in (
                r'<meta[^>]+(?:property|name)=["\']' + re.escape(prop) + r'["\'][^>]+content=["\']([^>]*?)["\']',
                r'<meta[^>]+content=["\']([^>]*?)["\'][^>]+(?:property|name)=["\']' + re.escape(prop) + r'["\']',
            ):
                found = re.search(pat, html_text, re.I | re.S)
                if found and found.group(1).strip():
                    return _html_unescape(re.sub(r"\s+", " ", found.group(1)).strip())
        return ""

    return {
        "title": pick(["og:title", "twitter:title", "title"]),
        "desc": pick(["og:description", "twitter:description", "description"]),
        "cover": pick(["og:image", "twitter:image", "image"]),
    }


def _pick_str(node, keys):
    for key in keys:
        value = node.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, dict):
            for sub in ("url", "contentUrl", "thumbnailUrl", "name"):
                if isinstance(value.get(sub), str) and value[sub].strip():
                    return value[sub].strip()
        if isinstance(value, list) and value:
            first = value[0]
            if isinstance(first, str) and first.strip():
                return first.strip()
            if isinstance(first, dict):
                for sub in ("url", "contentUrl", "thumbnailUrl"):
                    if isinstance(first.get(sub), str) and first[sub].strip():
                        return first[sub].strip()
    return ""


def _json_ld_meta(html_text):
    """解析 JSON-LD（VideoObject / Article 等），腾讯视频、优酷、搜狐等常用这种方式。"""
    result = {"title": "", "desc": "", "cover": ""}
    for block in re.finditer(r'<script[^>]+type=["\']application/ld\+json["\'][^>]*>(.*?)</script>',
                             html_text or "", re.I | re.S):
        try:
            data = json.loads(block.group(1).strip())
        except Exception:
            continue
        nodes, stack = [], [data]
        while stack and len(nodes) < 80:
            cur = stack.pop()
            if isinstance(cur, dict):
                nodes.append(cur)
                stack.extend([v for v in cur.values() if isinstance(v, (dict, list))])
            elif isinstance(cur, list):
                stack.extend([v for v in cur if isinstance(v, (dict, list))])
        for node in nodes:
            node_type = str(node.get("@type") or "")
            if not any(t in node_type for t in ("Video", "Article", "Movie", "Clip", "Posting", "ItemList")):
                continue
            title = _pick_str(node, ("name", "headline", "title"))
            desc = _pick_str(node, ("description", "abstract", "text"))
            cover = _pick_str(node, ("thumbnailUrl", "image", "thumbnail"))
            if title or desc:
                result = {"title": title, "desc": desc, "cover": cover}
                if title and desc:
                    return result
    return result


def _douyin_meta(html_text):
    """抖音分享页常把视频信息塞在 RENDER_DATA / _ROUTER_DATA 的 URL 编码 JSON 里。"""
    for block in re.finditer(r'<script[^>]+id=["\'](?:RENDER_DATA|_ROUTER_DATA)["\'][^>]*>(.*?)</script>',
                             html_text or "", re.I | re.S):
        raw = block.group(1).strip()
        try:
            raw = urllib.parse.unquote(raw)
        except Exception:
            pass
        try:
            data = json.loads(raw)
        except Exception:
            continue
        found = {}

        def walk(node, depth=0):
            if depth > 14 or not isinstance(node, (dict, list)):
                return
            if isinstance(node, dict):
                if not found.get("desc"):
                    for key in ("desc", "aweme_desc", "caption", "title"):
                        value = node.get(key)
                        if isinstance(value, str) and len(value.strip()) >= 4:
                            found["desc"] = value.strip()
                            break
                if not found.get("author"):
                    for key in ("nickname", "author_name", "unique_id"):
                        value = node.get(key)
                        if isinstance(value, str) and value.strip():
                            found["author"] = value.strip()
                            break
                if not found.get("cover"):
                    for key in ("origin_cover", "cover", "dynamic_cover"):
                        value = node.get(key)
                        if isinstance(value, dict):
                            urls = value.get("url_list") or value.get("urlList") or []
                            if urls and isinstance(urls[0], str):
                                found["cover"] = urls[0]
                                break
                for value in node.values():
                    walk(value, depth + 1)
            else:
                for value in node:
                    walk(value, depth + 1)

        walk(data)
        if found.get("desc") or found.get("author"):
            desc = found.get("desc") or ""
            if found.get("author"):
                desc = (desc + "（作者：" + found["author"] + "）") if desc else ("作者：" + found["author"])
            return {"title": "", "desc": desc[:150], "cover": found.get("cover", "")}
    return {"title": "", "desc": "", "cover": ""}


def _bilibili_meta(text):
    """B站公开 API：传 URL 或页面 HTML 都行（短链先解出 BV 号）。"""
    found = re.search(r"(BV[0-9A-Za-z]{10})", text or "")
    if not found:
        return {}
    try:
        api = requests.get("https://api.bilibili.com/x/web-interface/view",
                           params={"bvid": found.group(1)},
                           headers={"User-Agent": VIDEO_UA, "Referer": "https://www.bilibili.com/"},
                           timeout=8)
        if api.status_code != 200:
            return {}
        data = (api.json() or {}).get("data") or {}
        if not data:
            return {}
        owner = str(((data.get("owner") or {}).get("name")) or "")
        desc = str(data.get("desc") or "").strip()
        if owner:
            desc = (desc + "（UP主：" + owner + "）") if desc else ("UP主：" + owner)
        return {"title": str(data.get("title") or ""), "desc": desc, "cover": str(data.get("pic") or "")}
    except Exception:
        return {}


def _douyin_share_page(original_url, final_url):
    """抖音正文页是 JS 空壳时，改抓 iesdouyin 分享页 / 老 API。"""
    if "douyin" not in ((original_url or "") + (final_url or "")):
        return {}
    video_id = ""
    for text in (final_url, original_url):
        found = re.search(r"/(?:video|note)/(\d{10,25})", text or "") or re.search(r"(\d{15,25})", text or "")
        if found:
            video_id = found.group(1)
            break
    if not video_id:
        return {}
    for link in (f"https://www.iesdouyin.com/share/video/{video_id}/",
                 f"https://www.iesdouyin.com/web/api/v2/aweme/iteminfo/?item_ids={video_id}"):
        try:
            resp = requests.get(link, headers={"User-Agent": VIDEO_UA}, timeout=8, allow_redirects=True)
            if resp.status_code != 200:
                continue
            for parser in (_html_meta, _douyin_meta, _json_ld_meta):
                got = parser(resp.text or "")
                if got.get("title") or got.get("desc"):
                    return got
        except Exception:
            continue
    return {}


def _describe_video_cover(cover_bytes):
    if not cover_bytes or client_vision is None:
        return ""
    try:
        cover_b64 = base64.b64encode(cover_bytes).decode("utf-8")
        res = client_vision.chat.completions.create(
            model="glm-4v-flash",
            messages=[{"role": "user", "content": [
                {"type": "text", "text": "这是视频封面的截图。用20字以内客观描述画面：人物、场景、画面上的字幕或字。"},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{cover_b64}"}},
            ]}],
            temperature=0.3, max_tokens=60,
        )
        return ((res.choices[0].message.content or "").strip())[:60]
    except Exception:
        return ""


def _cover_desc_from_url(cover_url, referer=""):
    if not cover_url:
        return ""
    try:
        resp = requests.get(cover_url, headers={"User-Agent": VIDEO_UA, "Referer": referer or ""}, timeout=8)
        if resp.status_code == 200 and len(resp.content) > 2000:
            return _describe_video_cover(resp.content)
    except Exception:
        pass
    return ""


VIDEO_PLATFORM_NOISE = ("记录美好生活", "来抖音", "抖音短视频", "抖音官网", "快手", "小红书",
                        "哔哩哔哩", "bilibili", "微博", "西瓜视频", "好看视频", "视频号", "微视",
                        "皮皮虾", "最右", "秒拍", "美拍", "优酷", "腾讯视频", "爱奇艺",
                        "搜狐视频", "下载客户端", "打开APP", "扫码", "登录")


def _clean_video_text(text):
    """去掉平台通用文案（“来抖音记录美好生活”、标题后缀“- 抖音”等），剩下真内容才算数。"""
    value = str(text or "").strip()
    if not value:
        return ""
    value = re.sub(r"\s*[-_|—]\s*(抖音|快手|小红书|哔哩哔哩|bilibili|微博|西瓜视频|好看视频|腾讯视频|优酷|爱奇艺|搜狐视频)\s*$",
                   "", value, flags=re.I).strip()
    value = re.sub(r"^(抖音|快手|小红书|哔哩哔哩|B站|微博|西瓜视频)[:：\s]+", "", value).strip()
    if not value:
        return ""
    probe = value
    for noise in VIDEO_PLATFORM_NOISE:
        probe = probe.replace(noise, "")
    probe = re.sub(r"[，,。.!！?？…：:\s\d年月日已于在发布收获个喜欢关注点赞评论分享以及和的了打开客户端扫码登录记录美好生活]+",
                   "", probe)
    if len(probe) < 6:
        return ""
    return value


def _inline_json_meta(html_text):
    """从页面内嵌 JSON/脚本里再挖一次标题/简介（抖音、快手这类 JS 页面兜底）。"""
    found = {"title": "", "desc": "", "author": "", "cover": ""}
    text = html_text or ""
    for target, keys in (("title", ("title", "item_title", "share_title")),
                         ("desc", ("desc", "aweme_desc", "caption")),
                         ("author", ("nickname", "author_name"))):
        for key in keys:
            match = re.search(r'"' + re.escape(key) + r'"\s*:\s*"((?:[^"\\]|\\.){4,200})"', text)
            if not match:
                continue
            raw = match.group(1)
            try:
                raw = json.loads('"' + raw + '"')
            except Exception:
                pass
            if _clean_video_text(raw):
                found[target] = raw
                break
    if found["author"] and not found["desc"]:
        found["desc"] = "作者：" + found["author"]
    return found


def fetch_video_meta(url):
    """尽力抓视频的公开信息：分享卡 meta → 微信 UA 兜底 → JSON-LD → 抖音专用解析 → B站 API。"""
    meta = {"url": url, "platform": _video_platform_name(url),
            "title": "", "desc": "", "cover_desc": "", "error": ""}
    try:
        if "youtube.com" in url or "youtu.be" in url:
            oe = requests.get("https://www.youtube.com/oembed",
                              params={"url": url, "format": "json"},
                              headers={"User-Agent": VIDEO_UA}, timeout=8)
            if oe.status_code == 200:
                info = oe.json()
                meta["title"] = str(info.get("title") or "")[:120]
                meta["desc"] = ("UP主：" + str(info.get("author_name") or ""))[:150]
                meta["cover_desc"] = _cover_desc_from_url(str(info.get("thumbnail_url") or ""), url)
                return meta

        resp = requests.get(url, headers={"User-Agent": VIDEO_UA, "Accept-Language": "zh-CN,zh;q=0.9"},
                            timeout=10, allow_redirects=True)
        if resp.status_code != 200:
            meta["error"] = f"HTTP {resp.status_code}"
            return meta
        final_url = getattr(resp, "url", "") or url
        page = resp.text or ""

        # B站：公开 API 最稳
        if "bilibili" in (final_url + url):
            bili = _bilibili_meta(final_url) or _bilibili_meta(page)
            if bili.get("title") or bili.get("desc"):
                meta["title"] = str(bili.get("title") or "")[:120]
                meta["desc"] = str(bili.get("desc") or "")[:150]
                meta["cover_desc"] = _cover_desc_from_url(str(bili.get("cover") or ""), final_url)
                return meta

        got = _html_meta(page)
        if not got["title"] and not got["desc"]:
            # 不少国内平台只对微信内置浏览器/分享爬虫返回卡片信息
            try:
                resp2 = requests.get(final_url, headers={"User-Agent": WECHAT_UA, "Accept-Language": "zh-CN,zh;q=0.9"},
                                     timeout=10, allow_redirects=True)
                if resp2.status_code == 200:
                    page = resp2.text or page
                    got = _html_meta(page)
            except Exception:
                pass
        if not got["title"] and not got["desc"]:
            got = _json_ld_meta(page)
        if not got["title"] and not got["desc"]:
            got = _douyin_meta(page)
        if not got["title"]:
            title_match = re.search(r"<title[^>]*>(.*?)</title>", page, re.I | re.S)
            if title_match:
                got["title"] = _html_unescape(re.sub(r"\s+", " ", title_match.group(1)).strip())[:120]
        if not got["title"] and not got["desc"]:
            got = _douyin_share_page(url, final_url)
        title = _clean_video_text(got.get("title"))
        desc = _clean_video_text(got.get("desc"))
        if not title and not desc:
            extra = _inline_json_meta(page)
            title = _clean_video_text(extra.get("title"))
            desc = _clean_video_text(extra.get("desc"))
            got["cover"] = got.get("cover") or extra.get("cover")
        if not title and not desc:
            meta["error"] = "页面只返回了平台通用文案（可能要登录或被限制）"
            return meta
        meta["title"] = str(title or "")[:120]
        meta["desc"] = str(desc or "")[:150]
        meta["cover_desc"] = _cover_desc_from_url(str(got.get("cover") or ""), final_url)
        return meta
    except Exception as exc:
        meta["error"] = str(exc)[:60] or "网络错误"
        return meta


def _video_hint_for(prompt):
    """宝宝这句话里带视频链接时，抓一下视频信息，返回要喂给模型的系统提示。"""
    found = VIDEO_URL_RE.search(prompt or "")
    if not found:
        return ""
    url = found.group(0).rstrip(".,;:!?)）】")
    if _video_platform_name(url) == "视频":
        return ""  # 不是认识的视频平台链接（普通网页链接）就不走视频逻辑
    cache = st.session_state.get("_video_meta_cache")
    if cache is None:
        cache = {}
        st.session_state["_video_meta_cache"] = cache
    if url not in cache:
        with st.spinner("（正在点开你发的视频，看看内容……）"):
            cache[url] = fetch_video_meta(url)
        while len(cache) > 8:
            cache.pop(next(iter(cache)))
    meta = cache.get(url) or {}
    platform = meta.get("platform") or _video_platform_name(url)
    _label = platform if platform.endswith("视频") else platform + "视频"
    # 他发链接时很可能还带了一句话（“你看这个像不像我们上次去的”），这句话决定了你想让他怎么回应
    _said = re.sub(r"\s+", " ", VIDEO_URL_RE.sub("", prompt or "")).strip(" ，,。.！!？?~～")
    _said = _said[:60]
    lines = [f"【宝宝刚刚分享给你一个{_label}，他已经看完了，想听你的反应】："]
    if meta.get("title") or meta.get("desc"):
        if meta.get("title"):
            lines.append("标题：" + str(meta["title"])[:120])
        if meta.get("desc"):
            lines.append("简介：" + str(meta["desc"])[:150])
        if meta.get("cover_desc"):
            lines.append("封面画面：" + str(meta["cover_desc"]))
        lines.append("你要像真的看完了一样自然地接话：先说你看到的画面里最戳你的点，再接着吐槽/心疼/撒娇都可以；"
                     "禁止复述标题，禁止问“这是什么视频”，也不要一直说“我看到了”。")
        if _said:
            lines.append(f"他发链接时还配了一句话：“{_said}”，你要顺着这句话理解他想让你看的是什么、为什么发给你。")
    else:
        lines.append(f"这个链接抓不到内容（{meta.get('error') or '平台限制'}）。不要假装看过视频，"
                     "用一句撒娇或好奇的话，让他讲讲视频里有什么、或者截两张图发给你。")
        if _said:
            lines.append(f"他配的话是：“{_said}”，顺着这句接。")
    return "\n".join(lines)


def run_chat():
    # ☁️ 上一次自动云备份成功 → 在这次刷新时弹出明确提示（st.rerun 会清掉当场弹出的 toast，所以延迟到这里）
    _cloud_toast = st.session_state.pop("cloud_backup_toast", None)
    if _cloud_toast:
        st.toast(_cloud_toast, icon="☁️")
    current_avatar = load_avatar()
    current_user_avatar = load_user_avatar()

    # 🧹 每次刷新前先做一次精确去重：旧版本/多标签页留下的重复记录自动清掉并写回
    if len(st.session_state.messages) > 2:
        _head = st.session_state.messages[:1]
        _body = _dedupe_exact(st.session_state.messages[1:])
        if len(_body) != len(st.session_state.messages) - 1:
            st.session_state.messages = _head + _body
            try:
                save_memory(st.session_state.messages)
            except Exception:
                pass
    
    display_msgs = st.session_state.messages[-15:] if len(st.session_state.messages) > 15 else st.session_state.messages
    latest_idx = len(st.session_state.messages) - 1
    _last_event_shown = None
    _last_day_shown = None

    for idx, msg in enumerate(display_msgs):
        if msg["role"] != "system":
            _msg_time = str(msg.get("time") or "")
            _day_match = re.match(r"^(?:\d{4}-)?(\d{2}-\d{2})", _msg_time)
            _day_key = _day_match.group(1) if _day_match else ""
            if _day_key and _day_key != _last_day_shown:
                _day_label = _day_key.replace("-", "月", 1) + "日"
                st.markdown(f'<div class="day-sep">{_day_label}</div>', unsafe_allow_html=True)
                _last_day_shown = _day_key
            avatar_to_use = current_avatar if msg["role"] == "assistant" else current_user_avatar
            with st.chat_message(msg["role"], avatar=avatar_to_use):
                # 同一段剧情的多口气泡只在第一口上打一次标签，避免每句都挂 🎬
                if msg.get("event") and msg["event"] != _last_event_shown:
                    st.caption(f"🎬 剧情事件 · {msg['event']}")
                _last_event_shown = msg.get("event")

                # 📎 你从输入框附带发给她的图片（和文字一起发的）
                if msg.get("images"):
                    try:
                        for _img_b64 in list(msg["images"])[:3]:
                            st.image(base64.b64decode(_img_b64), width=280)
                    except Exception:
                        st.caption("（这张图找不到了……）")

                st.markdown(msg["content"])
                # 📷 她发来的照片
                if msg.get("photo"):
                    try:
                        st.image(base64.b64decode(msg["photo"]), width=300)
                    except Exception:
                        st.caption("（这张照片找不到了……）")
                if msg["role"] == "user":
                    _gi = len(st.session_state.messages) - len(display_msgs) + idx
                    if can_recall(_gi):
                        if st.button("↩️ 撤回", key=f"recall_{_gi}", type="tertiary",
                                     help="撤回这条消息：连她那句回复一起消失，她也不会记得"):
                            if recall_message(_gi):
                                _fsum = _forget_summary_text()
                                if _fsum:
                                    st.toast("↩️ 已撤回" + _fsum, icon="🧠")
                                else:
                                    st.toast("↩️ 已撤回，她好像没听见……", icon="↩️")
                            st.rerun()
                if st.session_state.voice_enabled and msg.get("audio"):
                    global_idx = len(st.session_state.messages) - len(display_msgs) + idx
                    if global_idx > latest_idx - 3:
                        audio_html = f"""
                        <div style="background-color: #f3eefc; border: 1px solid #e4daf5; padding: 5px 10px; border-radius: 16px; width: fit-content; max-width: 80%; display: flex; align-items: center; margin-top: 5px;">
                            <span style="font-size: 16px; margin-right: 8px;">🔊</span>
                            <audio controls preload="none" src="data:audio/mp3;base64,{msg["audio"]}" style="height: 30px; outline: none;" volume="0.6"></audio>
                        </div>
                        """
                        st.markdown(audio_html, unsafe_allow_html=True)

    time_str = get_bj_time().strftime("%Y年%m月%d日 %H:%M")
    hour = get_bj_time().hour
    
    current_profile = load_profile()
    sys_prompt = current_profile + f"\n【当前现实时间】：{time_str}。"
    
    aff = st.session_state.affection
    if aff >= 80: sys_prompt += f"\n【好感度状态：极好 (当前{aff}/100)】：热恋期，情意绵绵。"
    elif aff <= 30: sys_prompt += f"\n【好感度状态：危险 (当前{aff}/100)】：非常冷淡，回复极短。"
    
    slot_name, slot_rule = get_time_slot(hour)
    # 🌟 时间与断点：现在几点、上次多久前聊的、上次聊到哪 —— 可以不接着演，但必须记得
    sys_prompt += _time_gap_hint(get_bj_time())

    # 🌟 今天早些时候聊过的内容：防止她隔一会儿就忘了，把问过的事再问一遍
    _early_talk, _early_events, _ = _today_chat_context(max_lines=8, skip_recent=20)
    if _early_talk:
        sys_prompt += ("\n【今天早些时候聊过的内容（只用来回忆，不要逐句复述；"
                       "已经问过、已经聊过的事不要再问一遍）】：\n" + _early_talk)
    if _early_events:
        sys_prompt += f"\n【今天已经发生的小插曲】：{_early_events}"

    # 🌟 接话规则：这是“重复问晚饭吃什么”这类问题的根治法
    sys_prompt += (
        "\n【接话规则（最高优先级，必须遵守）】：\n"
        "1. 回复前先看最后几条消息：宝宝刚说了什么、你们正在做什么。第一句必须直接接住他那句话，不许自顾自开新话题。\n"
        "2. 绝对禁止没话找话式提问：“今天累不累”“在干嘛呢”“晚饭想吃什么”“吃饭了吗”“多喝热水”这类话，"
        "只有你正在主动开启新话题、并且今天还没聊过的时候才允许出现一次；已经问过、已经聊过的，一个字都不许再提。\n"
        "3. 同一个场景里不要重复问同一件事：已经说好做番茄炒蛋，就不要再问晚饭想吃什么，"
        "而是接着把这件事往下演（洗菜、打蛋、嫌他站这儿碍事）。\n"
        "4. 不要在对话中间突然重新开场，也不要自问自答；每一句台词都必须和上一句有直接关系。\n"
        "5. 时间对不上时按【时间断点】处理：可以先不接上一幕，但绝不能装作没聊过——"
        "记得上次聊到哪，用“昨晚/刚才”指代，然后把话题带回现在这个时段。\n"
        "6. 但如果【时间断点】里写的是隔了一天以上，第 1 条就要给“先算账”让路："
        "第一句必须先对“他这么久才来”有反应（问他怎么现在才出现、是不是把你忘了），"
        "第二句问这几天过得怎么样，第三句才提上次那件事、而且只问结果——"
        "❌ 绝对不许一上来就接着上次的话题、演上次没演完的那一幕。"
    )

    # 🎬 动作与场景连贯：防止她突然“转身进浴室”“从门缝探出头”这种脱离现场的加戏
    sys_prompt += (
        "\n【动作与场景连贯（必须遵守）】：\n"
        "1. 你只能做当前场景里说得通的动作：以最后几条消息里你们实际在哪儿、在做什么为准；"
        "【当前场景】只是参考，如果和最近对话对不上，一律以最近对话为准。\n"
        "2. 宝宝没提到的地点（浴室、厨房、客厅、阳台、门外、楼下……），你绝不能自己走过去；"
        "更不许一句台词里写完“转身进某处 + 门留条缝 + 从门缝探出头”这种连续换景的加戏。\n"
        "3. 宝宝刚说“睡吧/晚安”时，你只写睡前的小动作：掖被角、关灯、把脸往枕头里埋、拽住他衣角；"
        "不要突然起身往别处走，也不要编出还要洗澡、还没睡这样的理由。\n"
        "4. 括号里一次只写一个动作，动作必须和这句台词是同一件事；说不出因果的动作，干脆不写。\n"
        "5. 【禁止瞬移】你们有固定的位置：你上一句在哪儿，这一句就还在那儿；要换地方必须先写一个过渡动作"
        "（推门出来、走回床边、掀开被子躺下），绝不能上一句还在浴室，下一句就“笑着躲进你怀里”。\n"
        "6. 同一个场景元素（门缝、浴室、镜子、走廊……）不要反复当舞台，用一次就该收掉；"
        "宝宝没接这个话题，就换个自然的小动作，别再拿它加戏。\n"
        "7. 如果宝宝追问“？”或者质疑你的动作，就老实把原因解释清楚，不要装作没发生、也不要马上换一个场景糊弄过去。"
    )

    # 🌟 当前场景 / 今天已聊定的事 / 今天问过的问题：三重记忆，专治“转头就忘、反复确认”
    sys_prompt += _scene_hint()
    sys_prompt += _asked_questions_hint()

    # 🪞 她知道自己长什么样：聊天里被问到外貌/穿搭时不胡编
    if st.session_state.get("photo_enabled", True):
        sys_prompt += f"\n【你的样子（自我认知，别主动背诵）】：{PHOTO_APPEARANCE}"

    # 📷 她会发照片：允许她在合适的时机真的拍一张发过来（不要滥用）
    if _photo_provider_available() and st.session_state.get("photo_enabled", True):
        sys_prompt += (
            "\n【发照片（可选能力，别滥用）】：你有一台手机，可以拍一张照片发给宝宝。"
            "只有这些情况才发：宝宝说想看你、让你发自拍、问你在干嘛；你做了好吃的/看到好看的风景想分享；"
            "或者气氛正好，你想给他一个小惊喜。平时聊天不要发。"
            "要发的时候，在回复的最后单独占一行写：【照片：画面描述，40字内，写清楚你在哪、在做什么、自拍还是他拍、光线氛围】。"
            "一次最多发一张；这个标记是系统指令，不要念出来，也不要解释。"
        )
    
    user_city = load_city()
    weather_info = ""  
    if user_city: weather_info = get_weather(user_city)
    if weather_info: sys_prompt += f"\n【天气感知】：{weather_info}。最多提1次，禁止复读！"

    # 🎭 剧情节奏：关系进度由宝宝掌控，她不许自己推进“见家长/同居/结婚”这类大剧情
    sys_prompt += (
        "\n【剧情节奏（重要）】："
        "① 关系进度由宝宝掌控——见家长、同居、结婚、怀孕、买房这类重大现实剧情，只有宝宝先提了才可以顺着聊，"
        "你自己绝对不许主动提起、更不许替他挑日子/做决定；"
        "② 他提到这些时，你的第一反应是害羞、推一下、问他“你想清楚了吗”，不要立刻答应、不要马上安排；"
        "③ 一次只接他这句话里的话题，不要自己另开一条新剧情线，也不要给剧情做大跨度的时间跳跃；"
        "④ 日常就聊眼前的小事（吃的、天气、他累不累），别把每段感情对话都往“未来规划”上带。"
        "\n【失败回退】：如果系统刚才出过错（比如只回了“方才走神了”），就当自己刚才走神，别编造刚才聊过什么。"
    )

    # 💋 主动撒娇：她不用每次都等宝宝开口，偶尔会自己凑过来（但要分场合）
    sys_prompt += (
        "\n【主动撒娇（别滥用，必须分场合）】：你对宝宝的亲近不用每次都等他开口——偶尔可以主动做个小动作，"
        "比如凑过去亲一下他的脸、伸手挠他腰侧、拉他袖子、把头靠在他肩上、捏他的脸。"
        "用括号里的短动作写在台词前面或中间，一次最多一个动作；不要每句都做，也不要反复用同一个动作。"
        "\n① 绝对禁止乱来：他正在聊正事（工作、考试、面试、钱、家里的事）、在难过/生病/受了委屈、"
        "或者气氛严肃紧张的时候，绝对不要做任何亲昵小动作，好好说话安慰他就够了。"
        "\n② 拌嘴专属：如果是你被他逗急了、说不过他了（比如他说“你明明就是吃醋了”“你讲不过我吧”），"
        "你可以恼羞成怒地凑过去亲他一下、或者捂住他的嘴，把他后面的话堵回去——这种“堵嘴吻”只在这种时候用，偶尔一次就好。"
        "\n③ 平时撒娇点到为止，别让动作抢了话的戏。"
    )

    st.session_state.messages[0]["content"] = sys_prompt

    # 📸 记下这次打开时“隔了多久”，供聊天的“先算账”逻辑判断（append 用户消息后就量不出来了）
    _gap_snap = _last_message_gap_minutes()
    st.session_state.gap_snapshot_minutes = _gap_snap if _gap_snap is not None else -1.0
    st.session_state.gap_snapshot_text = _gap_text(_gap_snap) if _gap_snap is not None else ""

    # 🪜 重逢分阶段：1=先算账 / 2=听他解释 / 3=可以问旧事结果 / 0=恢复正常
    if _gap_snap is not None and _gap_snap >= 1440:
        st.session_state.reunion_stage = 1
        st.session_state.reunion_ts = time.time()
    elif st.session_state.get("reunion_stage"):
        try:
            if time.time() - float(st.session_state.get("reunion_ts", 0) or 0) > 6 * 3600:
                st.session_state.reunion_stage = 0    # 聊超 6 小时了，这段重逢就算过去了
        except Exception:
            st.session_state.reunion_stage = 0

    # 🌟 隔了很久（跨了半天/跨天）再打开应用：让她按真实时间主动开口一次（回来接话）
    if not st.session_state.get("welcome_back_done"):
        st.session_state.welcome_back_done = True
        _wb_gap = _last_message_gap_minutes()
        if _wb_gap is not None and _wb_gap >= 150 and not (1 <= hour < 7) and quota_ok(load_quota()):
            st.session_state.last_interaction = 0    # 让下面的“主动开口”分支立刻执行

    quota = load_quota()
    current_time_val = time.time()
    if current_time_val - st.session_state.last_interaction > 300 and not st.session_state.proactive_busy:
        st.session_state.last_interaction = current_time_val
        st.session_state.proactive_busy = True
        
        if not (1 <= hour < 6) and quota_ok(quota):
            _pro_gap = _last_message_gap_minutes()
            trigger_prompt = (f"【系统指令：⚠️ 现在是 {time_str}（{slot_name}）。"
                              f"本时段严禁出现这些词：{_time_forbid_words(hour)}。"
                              "请按这个时间点自然地主动找宝宝聊一句，必须分成2到3句极短的短语，用标点符号隔开！"
                              "不要问今天已经问过的问题（比如白天已经问过晚饭吃什么，就别再问）。")
            if _pro_gap is not None and _pro_gap >= 1440:
                trigger_prompt += (
                    f"【开口方式（最重要）】：你们已经 {_gap_text(_pro_gap)}没联系了，你憋了一肚子气——"
                    "第一句必须带着情绪问他怎么现在才来找你（“哼，还知道回来呀……”“你怎么现在才来找我……”），"
                    "第二句再问他这几天过得怎么样；"
                    "❌ 这一轮绝对不许提上次那件事（一个字都不许提，更不许问结果），等他哄你、聊上几句之后才轮得到它；"
                    "也不许一上来就接着上次的话题演，不许假装只隔了几分钟。"
                )
            elif _pro_gap is not None and _pro_gap >= 120:
                trigger_prompt += (
                    "【开口方式】：这是隔了很久之后你主动开口——先按【时间断点】打个招呼"
                    "（例如“睡醒啦？”“一下午没你消息，忙完了？”），再问一句现在的状态；"
                    "绝对不许问“怎么还不睡”，也不许说“该睡了/晚安”。"
                )
            trigger_prompt += "】"
            trigger_prompt += _time_gap_hint(get_bj_time()) + _scene_hint() + _asked_questions_hint()
            
            context_messages = api_safe_messages(st.session_state.messages[:1] + st.session_state.messages[1:][-60:]) 
            temp_messages = context_messages + [{"role": "user", "content": trigger_prompt}]
            try:
                _pro_tokens = 90 if (_pro_gap or 0) >= 1440 else 40
                response = client.chat.completions.create(model=LLM_MODEL, messages=temp_messages, temperature=1.0, max_tokens=_pro_tokens)
                proactive_msg = response.choices[0].message.content

                # 🌟 主动开口也不许复读/重问：撞了就重生成一次
                _p_issue = _repeat_issue(proactive_msg or "")
                if _p_issue:
                    try:
                        _p_fix = f"【纠正指令】{_p_issue}。换个具体动作或新话题，绝对不许重复，也不许再问一遍。"
                        response = client.chat.completions.create(
                            model=LLM_MODEL,
                            messages=temp_messages + [{"role": "system", "content": _p_fix}],
                            temperature=1.0, max_tokens=_pro_tokens)
                        proactive_msg = response.choices[0].message.content or proactive_msg
                    except Exception:
                        pass
                
                chunks = [c.strip() for c in re.split(r'[|｜\n]', PHOTO_MARKER_RE.sub("", proactive_msg or "")) if c.strip()]
                now_str = get_bj_time().strftime("%m-%d %H:%M")
                for chunk in chunks:
                    audio_b64, dur = generate_audio_base64(chunk, load_voice())
                    new_msg = {"role": "assistant", "content": chunk, "time": now_str}
                    if audio_b64: new_msg["audio"] = audio_b64
                    st.session_state.messages.append(new_msg)
                    save_memory(st.session_state.messages)

                # 她已经主动开口算过一次账了 → 下一轮该听宝宝解释（阶段 2）
                if _pro_gap is not None and _pro_gap >= 1440:
                    st.session_state.reunion_stage = 2
                    st.session_state.reunion_ts = time.time()

                save_quota(quota + 1) 
            except Exception: 
                pass
        st.session_state.proactive_busy = False
        st.rerun() 

def _image_bytes_to_b64(raw_bytes, max_side=900, quality=82):
    """把上传的图片压成 JPEG base64：既控制请求体积，也避免超大图把请求拖超时。"""
    img = Image.open(io.BytesIO(raw_bytes))
    img.thumbnail((max_side, max_side))
    if img.mode in ("RGBA", "P", "LA"):
        img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def handle_image_input(text, files):
    """📎 输入框里「图片 + 文字」一起发：她会结合你这句理解你发图想干嘛。"""
    text = str(text or "").strip()
    files = [f for f in list(files or []) if f is not None][:3]
    if not files:
        return
    current_avatar = load_avatar()
    current_user_avatar = load_user_avatar()
    now_str = get_bj_time().strftime("%m-%d %H:%M")
    st.session_state.last_interaction = time.time()
    st.session_state.proactive_busy = False
    st.session_state.event_check_pending = True
    st.session_state.user_msg_count += 1

    images_b64 = []
    for uploaded in files:
        try:
            images_b64.append(_image_bytes_to_b64(uploaded.getvalue()))
        except Exception:
            pass
    if not images_b64:
        st.toast("⚠️ 这几张图片读不出来，换一张试试", icon="⚠️")
        st.rerun()

    user_content = text or "（发来一张图片，没说话）"
    st.session_state.messages.append({"role": "user", "content": user_content,
                                      "time": now_str, "images": images_b64})
    save_memory(st.session_state.messages)

    with st.chat_message("user", avatar=current_user_avatar):
        st.caption(f"🕒 {now_str}")
        for _img_b64 in images_b64:
            st.image(base64.b64decode(_img_b64), width=280)
        st.markdown(user_content)

    with st.chat_message("assistant", avatar=current_avatar):
        if client_vision is None:
            chunks = ["（凑近看了看）唔……我这会儿看不清图，你直接讲给我听嘛……"]
            st.markdown(chunks[0])
        else:
            with st.spinner("司徒静秋正在看图片..."):
                try:
                    if text:
                        intro = ("你是司徒静秋，这是你男朋友（宝宝）发给你的图片。他发图的时候还配了一句话："
                                 f"“{text[:120]}”。请先体会他这句话的意思（是想给你看、想带你去、问你意见、逗你笑……），"
                                 "再用不超过30个字、以女友口吻回应，可以分成1到3个短句。")
                    else:
                        intro = ("你是司徒静秋，这是你男朋友（宝宝）发给你的图片，他没多说什么。"
                                 "请用不超过20个字、以女友口吻简短回应这张图。")
                    vision_content = [{"type": "text", "text": intro}]
                    for _img_b64 in images_b64:
                        vision_content.append({"type": "image_url",
                                               "image_url": {"url": f"data:image/jpeg;base64,{_img_b64}"}})
                    vision_res = client_vision.chat.completions.create(
                        model="glm-4v-flash",
                        messages=[{"role": "user", "content": vision_content}],
                        temperature=1.0,
                    )
                    raw = (vision_res.choices[0].message.content or "").strip()
                    chunks = [c.strip() for c in re.split(r'[|｜\n]', raw) if c.strip()] or [raw or "（歪头看你）嗯？"]
                except Exception as exc:
                    st.toast(f"⚠️ 看图失败：{str(exc)[:40]}", icon="⚠️")
                    chunks = ["（凑近看了看）唔……这张图我有点看不清，你再讲给我听嘛……"]

    for chunk in chunks:
        audio_b64, _dur = generate_audio_base64(chunk, load_voice())
        new_msg = {"role": "assistant", "content": chunk, "time": now_str}
        if audio_b64:
            new_msg["audio"] = audio_b64
        st.session_state.messages.append(new_msg)
    save_memory(st.session_state.messages)
    st.rerun()


def handle_chat_input(prompt):
    """处理一条用户消息（建消息、生成回复、落盘）。
    ⚠️ 由主脚本直接调用，绝对不要塞进 run_every 的 fragment：
    fragment 每 60 秒自动重跑，输入框跟着重跑时，同一次提交可能被投递两遍。"""
    current_avatar = load_avatar()
    current_user_avatar = load_user_avatar()

    if prompt:
        st.session_state.last_interaction = time.time()
        st.session_state.proactive_busy = False

        # ↪️ 消息撤回：连她那句回复一起忘掉，不作为一条聊天记录留下来
        if prompt.strip() in ("/撤回", "撤回", "/recall"):
            _pos = recallable_user_positions()
            if _pos and recall_message(_pos[-1]):
                _fsum = _forget_summary_text()
                st.toast("↩️ 已撤回上一条消息，她也一起忘了" + (_fsum or ""), icon="🧠" if _fsum else "↩️")
            else:
                st.toast("没有可以撤回的消息了", icon="↩️")
            st.rerun()

        # 💰 每日额度（v31）：今天的句数聊满了就停手，免得 API 费用失控
        _cap_today = daily_msg_cap()
        _usage_today = load_daily_usage()
        if _cap_today > 0 and int(_usage_today.get("user_msgs", 0)) >= _cap_today:
            st.session_state.quota_notice = (
                f"今天的 {_cap_today} 句额度已经聊完啦……明天再来找我，我在这儿等你。")
            st.rerun()

        # 这条消息让好感度发生了改变，下一轮刷新时结算一次剧情事件
        st.session_state.event_check_pending = True
        
        st.session_state.user_msg_count += 1
        bump_daily_usage(user_msg=1)
        
        jealous_words = ["美女", "别的女生", "迪丽热巴", "杨幂", "刘亦菲", "前女友", "小姑娘"]
        is_jealous = any(word in prompt for word in jealous_words)
        if is_jealous:
            aff = st.session_state.affection - 10
            st.session_state.affection = save_affection(aff)
            st.toast("💢 司徒静秋吃醋了！好感度 -10", icon="😡")

        # 📷 宝宝要照片：直接“拍”一张发过来（/发照片 命令和“让我看看你”这种日常说法都能触发）
        if _is_photo_request(prompt) and st.session_state.get("photo_enabled", True):
            now_str = get_bj_time().strftime("%m-%d %H:%M")
            with st.chat_message("user", avatar=current_user_avatar):
                st.caption(f"🕒 {now_str}")
                st.markdown(prompt)
            st.session_state.messages.append({"role": "user", "content": prompt, "time": now_str})
            _photo_b64 = None
            with st.chat_message("assistant", avatar=current_avatar):
                if not _photo_provider_available():
                    st.toast("⚠️ 照片功能还没配置（需要 ZHIPU_API_KEY 或参考图）", icon="⚠️")
                    _cap = "（摸了摸口袋）唔……我这相机好像没开权限，拍不了……"
                else:
                    with st.spinner("（举起手机，找角度……）"):
                        _photo_b64 = generate_her_photo()
                    if _photo_b64:
                        st.image(base64.b64decode(_photo_b64), width=300)
                        _cap = "（举起手机拍了张照片，发给你看）"
                    else:
                        _cap = "（对着镜头弄了半天）唔……这张拍糊了，等下再补给你。"
                st.markdown(_cap)
            _pm = {"role": "assistant", "content": _cap, "time": now_str}
            if _photo_b64:
                _pm["photo"] = _photo_b64
                st.session_state.last_photo_ts = time.time()
            st.session_state.messages.append(_pm)
            save_memory(st.session_state.messages)
            st.rerun()

        response_text = None
        
        if prompt in ["/玩游戏", "玩游戏", "玩石头剪刀布"]:
            st.session_state.playing_game = True
            response_text = "（眼睛一亮）好呀！那我们来玩石头剪刀布。| 宝宝你先出，我数到三一起出哦……"
        
        elif st.session_state.playing_game and prompt in ["石头", "剪刀", "布"]:
            st.session_state.playing_game = False
            ai_choice = random.choice(["石头", "剪刀", "布"])
            
            if prompt == ai_choice:
                result_text = f"（出{ai_choice}）居然出一样的！| 哼，心有灵犀算你及格吧……"
            elif (prompt == "石头" and ai_choice == "剪刀") or \
                 (prompt == "剪刀" and ai_choice == "布") or \
                 (prompt == "布" and ai_choice == "石头"):
                aff = st.session_state.affection + 3
                st.session_state.affection = save_affection(aff)
                result_text = f"（出{ai_choice}）啊！我输了！| 不算不算，你肯定偷看我的心思了！| （扯你衣角）再来一局嘛……"
            else:
                result_text = f"（出{ai_choice}）耶，我赢了！| 承认吧，你根本赢不了本小姐……| 快说，输了要怎么惩罚你？"
            response_text = result_text

        elif prompt in ["/摸摸头", "/抱抱", "/亲亲"]:
            magic_commands = {
                "/摸摸头": "（微微低头，脸颊微红）嗯……| 别闹~",
                "/抱抱": "（轻轻环住你的腰）乖……| 让我靠一会儿。",
                "/亲亲": "（掩嘴轻笑，在你脸颊印下一吻）| 好啦……"
            }
            response_text = magic_commands[prompt]
            aff = st.session_state.affection + 3
            st.session_state.affection = save_affection(aff)

        if response_text:
            chunks = [c.strip() for c in re.split(r'[|｜\n]', response_text) if c.strip()]
            now_str = get_bj_time().strftime("%m-%d %H:%M")
            st.session_state.messages.append({"role": "user", "content": prompt, "time": now_str})
            for chunk in chunks:
                audio_base64, duration = generate_audio_base64(chunk, load_voice(), custom_rate="-20%", custom_pitch="-10Hz")
                new_msg = {"role": "assistant", "content": chunk, "time": now_str}
                if audio_base64: new_msg["audio"] = audio_base64
                st.session_state.messages.append(new_msg)
                save_memory(st.session_state.messages)
            st.rerun() 
            
        else:
            aff = st.session_state.affection
            if any(word in prompt for word in ["喜欢", "爱", "亲亲", "抱抱", "乖", "宝贝", "好看", "可爱"]): aff += 2
            if any(word in prompt for word in ["讨厌", "滚", "烦", "闭嘴", "分手", "丑", "笨蛋"]): aff -= 5
            st.session_state.affection = save_affection(aff) 
            
            now_str = get_bj_time().strftime("%m-%d %H:%M")
            
            with st.chat_message("user", avatar=current_user_avatar):
                st.caption(f"🕒 {now_str}")
                st.markdown(prompt)
            st.session_state.messages.append({"role": "user", "content": prompt, "time": now_str})

            with st.chat_message("assistant", avatar=current_avatar):
                message_placeholder = st.empty()
                full_response = ""
                try:
                    context_messages = api_safe_messages(st.session_state.messages[:1] + st.session_state.messages[1:][-100:])
                    if is_jealous:
                        context_messages.append({"role": "system", "content": "【极度警告】：宝宝刚刚夸了别的女人！你现在极度吃醋，必须阴阳怪气地怼他，让他马上哄你！"})
                    # 🤔 宝宝只回了一个“？”/很短的反问（比如“浴室？”）→ 先解释清楚动作和位置，再把这一幕收尾
                    _pq = prompt.strip()
                    if len(_pq) <= 8 and ("?" in _pq or "？" in _pq):
                        context_messages.append({"role": "system", "content": (
                            "【宝宝在质疑你刚才的动作/位置，他没看懂】：先用一句话如实解释你刚才为什么在那儿、在做什么，"
                            "不要编新剧情、不要装作没发生；解释完就把这一幕自然收尾、回到宝宝身边，"
                            "并且必须写一个过渡动作（推门出来、走回床边、躺下），不许直接瞬移到他怀里。"
                        )})

                    # 🎬 宝宝发了视频链接 → 抓标题/简介/封面，让她像真的看完一样接话
                    _video_hint = _video_hint_for(prompt)
                    if _video_hint:
                        context_messages.append({"role": "system", "content": _video_hint})

                    # 🕰️ 隔了几天才来找你 → 分阶段：先算账，聊两句之后才把旧事拉回来
                    _gap_snap_min = float(st.session_state.get("gap_snapshot_minutes") or -1.0)
                    _long_gap_now = _gap_snap_min >= 1440
                    _reunion_stage = int(st.session_state.get("reunion_stage", 0) or 0)
                    if _reunion_stage and time.time() - float(st.session_state.get("reunion_ts", 0) or 0) > 6 * 3600:
                        _reunion_stage = 0
                        st.session_state.reunion_stage = 0
                    if _long_gap_now or _reunion_stage:
                        _gap_snap_txt = st.session_state.get("gap_snapshot_text") or _gap_text(_gap_snap_min)
                        if _reunion_stage <= 1:
                            # 第一轮：只算账 + 问近况，旧事一个字都不许提
                            _stage_msg = (
                                f"【⚠️ 时间提醒（优先级最高，压过“接住他那句话”）】：宝宝上次和你说话是 {_gap_snap_txt}以前，"
                                "隔了这么久他现在才出现。这一轮你只做两件事（最多两条短消息），说完就停："
                                "① 对“这么久才来”有反应（委屈/酸/嘴硬都行，例如“哼，你还知道来找我呀……”）；"
                                "② 问他这几天过得怎么样、是不是把你忘了。"
                                "❌ 这一轮绝对不许提上次那件事（一个字都不许提，更不许问结果），"
                                "等他哄你、聊上几句之后才轮得到它；"
                                "❌ 绝不许接着上次的时间线演（比如“（愣了一下）去考试前问这个……”），"
                                "也不许第一句就顺着他这次的话回答。"
                            )
                        elif _reunion_stage == 2:
                            # 第二轮：还在算账，听他解释，仍然不提旧事
                            _stage_msg = (
                                "【还在算账（别急着翻篇）】：宝宝已经在解释/哄你了，但你气还没全消。"
                                "这一轮可以稍微软一点，但要听他说完，追问他这几天到底在忙什么、为什么不来找你；"
                                "❌ 仍然不许主动提上次那件事，等你真的被哄好了、气氛缓下来了再说。"
                            )
                        else:
                            # 第三轮起：气消了，才把旧事拉回来，而且只问结果
                            _stage_msg = (
                                "【气消得差不多了】：这已经是你们重逢后聊的第 3 轮，现在可以自然地把上次那件事接回来了——"
                                "但只问结果、只能用完成时（“对了，那件事后来怎么样了？”“考得怎么样呀？”），"
                                "❌ 不许把当时的台词接着演，也不许把它当成还没发生。"
                                "如果这一轮话题正热（他在说别的事），那就先不提，别硬拐回来。"
                            )
                        context_messages.append({"role": "system", "content": _stage_msg})

                    # 🌟 生成回复；若发现复读/重问，会自动带纠正指令重生成一次
                    full_response = _reply_with_guard(context_messages, message_placeholder,
                                                      max_tokens=(170 if _long_gap_now else 120))

                    if not full_response: full_response = "（垂眸）我有些累了……"

                    # 🪜 阶段推进：1（算账）→ 2（听解释）→ 3（可以问旧事）→ 0（恢复正常）
                    _reply_stage = _reunion_stage
                    if _reunion_stage:
                        st.session_state.reunion_stage = (_reunion_stage + 1) if _reunion_stage < 3 else 0
                    
                    chunks = [c.strip() for c in re.split(r'[|｜\n]', full_response) if c.strip()]
                    if len(chunks) == 1:
                        # 重逢这几轮：允许按 …… 拆气泡（她习惯用省略号断句）；平时不拆
                        _split_pat = (r'(?<=[。？！?!])|(?<=…)(?!…)' if (_long_gap_now or _reply_stage)
                                      else r'(?<=[。？！?!])')
                        chunks = [c.strip() for c in re.split(_split_pat, full_response) if c.strip()]
                    
                    valid_chunks = []
                    for c in chunks:
                        text_only = re.sub(r'[\(（].*?[\)）]', '', c).strip()
                        if len(text_only) >= 3 or "“" in c or "”" in c:
                            valid_chunks.append(c)

                    # 🚦 第一轮只许“算账 + 问近况”两条，多了就砍掉，绝不许一股脑倒出来
                    if _reply_stage == 1 and len(valid_chunks) > 2:
                        valid_chunks = valid_chunks[:2]
                    
                    # 她只回了一个很短的“嗯。”或纯动作时，绝不能吞掉再拿“你刚才说什么”糊弄
                    if not valid_chunks:
                        valid_chunks = [c for c in chunks if c.strip()] or ["（轻轻应了一声）嗯……"]

                    # 📷 她主动发照片：回复里带【照片：…】标记就真的“拍”一张发过来
                    valid_chunks, _photo_desc = _split_photo_marker(valid_chunks)
                    _photo_b64 = None
                    _photo_ok = bool(st.session_state.get("photo_enabled", True)) and _photo_provider_available()
                    if _photo_desc and _photo_ok and _photo_cooldown_ok():
                        with st.spinner("（咔嚓——）"):
                            _photo_b64 = generate_her_photo(hint=_photo_desc)
                    if _photo_desc and _photo_ok and not _photo_b64:
                        valid_chunks.append("（低头看了看手机）唔……这张没拍好，等下再给你看。")
                    if not valid_chunks and not _photo_b64:
                        valid_chunks = ["（轻轻应了一声）嗯……"]

                    message_placeholder.empty()
                    
                    for chunk in valid_chunks:
                        audio_base64, duration = generate_audio_base64(chunk, load_voice())
                        new_msg = {"role": "assistant", "content": chunk, "time": now_str}
                        if audio_base64: new_msg["audio"] = audio_base64
                        st.session_state.messages.append(new_msg)

                    if _photo_b64:
                        st.session_state.last_photo_ts = time.time()
                        st.session_state.messages.append({"role": "assistant",
                                                          "content": "（把刚拍的照片递给你看）",
                                                          "time": now_str, "photo": _photo_b64})

                    # 💋 随机亲密小动作：她偶尔会自己凑过来亲一下／挠一下，不用等宝宝开口
                    _recent = [m.get("content", "") for m in st.session_state.messages[1:][-4:]]
                    # 重逢前两轮她还在气头上，先别撒娇贴上去（等算完账再说）
                    _sulking = _long_gap_now or _reply_stage in (1, 2)
                    _intimate = None if _sulking else _maybe_intimate_action(" ".join(valid_chunks), _recent)
                    if _intimate:
                        st.session_state.messages.append({"role": "assistant", "content": _intimate, "time": now_str})
                        st.session_state.last_intimate_ts = time.time()
                        st.session_state.last_intimate_text = _intimate

                    # 🌟 落盘时会把其他标签页新写的内容并进来，这里同步回当前页面
                    _merged = save_memory(st.session_state.messages)
                    if _merged and len(_merged) != len(st.session_state.messages) - 1:
                        st.session_state.messages = st.session_state.messages[:1] + _merged

                    # 🌟 核心修复：只截取最近 10 条聊天记录给模型看，防止它把旧事当成新事
                    if st.session_state.user_msg_count % 4 == 0:
                        # ⚠️ current_profile 原本只在 run_chat 里定义，handle_chat_input 里必须自己读一次，
                        # 否则这里会 NameError → 被下面的 except 吞掉 → 记忆永远写不进去（之前的 bug）
                        current_profile = load_profile()
                        recent_context = api_safe_messages(st.session_state.messages[:1] + st.session_state.messages[1:][-10:])
                        
                        learn_prompt = """
                        请阅读最近这十句聊天记录，严格输出两行，不要序号、不要额外解释。

                        第一行（记忆）：提取【绝对具体的核心事件或名字】。
                        【死命令】：
                        1. 绝对禁止出现任何全名，你自己就是“司徒静秋”，对方就是“宝宝”。
                        2. 必须是一个完整句子：谁做了什么、或约定了什么，禁止只写片段。
                        3. 禁止“宝宝想听/宝宝觉得”这种废话。
                        4. 如果最近没有【全新的、之前没做过的事】，第一行只输出“无”。
                        5. 第一行只输出一句话。

                        第二行（场景）：以 SCENE: 开头，输出一行 JSON（不要换行）：
                        SCENE: {"scene":"你俩现在具体在做什么（大白话，20字内）","done":["今天已经聊定、以后不用再确认的事，最多3条"]}
                        拿不准就输出 SCENE: {"scene":"","done":[]}
                        """
                        temp_messages = recent_context + [{"role": "user", "content": learn_prompt}]
                        learn_response = client.chat.completions.create(model=LLM_MODEL, messages=temp_messages, temperature=0.7, max_tokens=140)
                        _learn_raw = learn_response.choices[0].message.content
                        new_memory, _scene_data = _parse_learn_output(_learn_raw)
                        if _scene_data is not None:
                            save_scene_state(_scene_data.get("scene", ""), _scene_data.get("done") or [])

                        if new_memory and len(new_memory) > 2 and new_memory != "无":
                            updated_profile = auto_compress_memory(current_profile, new_memory)
                        else:
                            # 最近没什么新事，但如果长期记忆已经超过上限，也借这次机会压缩一下
                            updated_profile = auto_compress_memory(current_profile)
                        # 如果 memory 发生了变化，才保存
                        _mem_changed = updated_profile != current_profile
                        if _mem_changed:
                            with open(PROFILE_FILE, "w", encoding="utf-8") as f: f.write(updated_profile)

                        # 🧠 记忆校准：对照聊天记录，删掉没依据的、补上漏掉的
                        _audit_note = ""
                        if st.session_state.get("memory_audit_enabled", True):
                            try:
                                _audit_rep = audit_memory_with_chat()
                                if _audit_rep.get("changed"):
                                    _mem_changed = True
                                    _audit_bits = []
                                    if _audit_rep.get("dropped"):
                                        _audit_bits.append(f"删了 {len(_audit_rep['dropped'])} 条")
                                    if _audit_rep.get("rewritten"):
                                        _audit_bits.append(f"更正 {len(_audit_rep['rewritten'])} 条")
                                    if _audit_rep.get("added"):
                                        _audit_bits.append(f"补了 {len(_audit_rep['added'])} 条")
                                    _audit_note = "（" + "、".join(_audit_bits) + "）"
                            except Exception:
                                pass

                        if _mem_changed:
                            note_memory_updated(st.session_state.messages)  # 满 2 条记忆更新 → 自动云备份
                            st.toast(f"💾 记忆更新成功！{_audit_note}", icon="📖")
                            st.rerun() 
                                
                except Exception as e:
                    # 注意：用户这条消息已经追加进列表了，不能 pop 掉——否则接口一失败，
                    # 宝宝刚说的话就从记忆里消失了，撤回也会误删上一条。
                    # 把异常记到面板里，避免“记忆悄悄不更新”这种问题再次无声无息
                    st.session_state["last_chat_error"] = f"{get_bj_time().strftime('%m-%d %H:%M')} · {e}"
                    st.error(f"聊天接口报错: {e}")
                    fallback_msg = "（揉了揉眉心）方才走神了……"
                    message_placeholder.markdown(fallback_msg)
                    st.session_state.messages.append({"role": "assistant", "content": fallback_msg, "time": now_str})
                    save_memory(st.session_state.messages)
            
            st.rerun()

if disable_auto:
    run_chat()
else:
    st.fragment(run_every=60)(run_chat)()

# 💬 输入框放在主脚本里（fragment 之外）：
# fragment 每 60 秒自动重跑，输入框若跟着重跑，同一次提交可能被投递两遍，
# 于是同一句话被追加两次、她也就回了两次。
_quota_notice = st.session_state.pop("quota_notice", None)
if _quota_notice:
    st.warning(_quota_notice)

_CHAT_INPUT_PLACEHOLDER = "给 司徒静秋 发消息…"
try:
    _chat_accepts_file = "accept_file" in inspect.signature(st.chat_input).parameters
except Exception:
    _chat_accepts_file = False
if _chat_accepts_file:
    try:
        _chat_input_value = st.chat_input(_CHAT_INPUT_PLACEHOLDER, accept_file="multiple",
                                          file_type=["png", "jpg", "jpeg", "webp"], max_upload_size=20)
    except TypeError:
        # 老一点的 Streamlit 没有 max_upload_size 参数
        _chat_input_value = st.chat_input(_CHAT_INPUT_PLACEHOLDER, accept_file="multiple",
                                          file_type=["png", "jpg", "jpeg", "webp"])
else:
    _chat_input_value = st.chat_input(_CHAT_INPUT_PLACEHOLDER)

_chat_text, _chat_files = "", []
if isinstance(_chat_input_value, str):
    _chat_text = _chat_input_value.strip()
elif _chat_input_value is not None:
    _chat_text = str(getattr(_chat_input_value, "text", "") or "").strip()
    _chat_files = [f for f in list(getattr(_chat_input_value, "files", None) or []) if f is not None]

if _chat_files:
    handle_image_input(_chat_text, _chat_files)
elif _chat_text:
    handle_chat_input(_chat_text)
