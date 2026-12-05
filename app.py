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
import requests 
from PIL import Image 
import io           
import random 

try:
    import edge_tts
except ImportError:
    edge_tts = None

import asyncio

try:
    import nest_asyncio
    nest_asyncio.apply()
except ImportError:
    nest_asyncio = None

# ================= 1. 读取 API 与 云备份配置 =================
RAW_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
API_KEY = RAW_API_KEY.encode("ascii", "ignore").decode("ascii") if RAW_API_KEY else ""

ZHIPU_API_KEY = os.getenv("ZHIPU_API_KEY", "")
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")
GITHUB_REPO = os.getenv("GITHUB_REPO", "")

if not API_KEY:
    st.error("⚠️ 找不到 DeepSeek API Key，请检查云平台的 Secrets 设置。")
    st.stop()

client = OpenAI(api_key=API_KEY, base_url="https://api.deepseek.com")
client_vision = OpenAI(api_key=ZHIPU_API_KEY, base_url="https://open.bigmodel.cn/api/paas/v4/") if ZHIPU_API_KEY else None

# ================= 2. 核心时间函数 =================
def get_bj_time():
    # 北京时间固定 UTC+8，用带时区的时间，避免 utcnow() 的废弃告警
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))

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
SETTINGS_FILE = "settings.json"
MEMORY_ARCHIVE_FILE = "memory_archive.txt"
MEMORY_MAX_ENTRIES = 40   # 记忆超过这个条数，最早的会被归档，避免无限撑大 prompt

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

def load_memory():
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            try: return [msg for msg in json.load(f) if msg.get("role") != "system"]
            except: return []
    return []

def save_memory(messages, merge=True):
    clean_messages = []
    for msg in messages:
        if msg.get("role") != "system":
            clean_msg = {"role": msg["role"], "content": msg["content"]}
            if "time" in msg: clean_msg["time"] = msg["time"]
            clean_messages.append(clean_msg)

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
            merged.insert(pos, {"role": fm["role"], "content": fm["content"], "time": fm.get("time", "")})

    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(merged[-300:], f, ensure_ascii=False, indent=2)

    if GITHUB_TOKEN and GITHUB_REPO and len(merged) % 10 == 0:
        auto_cloud_backup(messages, silent=True)

    return merged

def auto_cloud_backup(messages, silent=False):
    if not GITHUB_TOKEN or not GITHUB_REPO: return False
    try:
        backup_data = json.dumps({
            "profile": load_profile(), 
            "chat": messages,
            "affection": st.session_state.get("affection", 50),
            "settings": load_settings()
        }, ensure_ascii=False)
        
        url = f"https://api.github.com/repos/{GITHUB_REPO}/contents/auto_backup.json"
        headers = {"Authorization": f"token {GITHUB_TOKEN}", "Accept": "application/vnd.github.v3+json"}
        
        res = requests.get(url, headers=headers)
        sha = res.json().get("sha") if res.status_code == 200 else None
        
        data = {
            "message": f"Auto backup: {get_bj_time().strftime('%Y-%m-%d %H:%M:%S')}",
            "content": base64.b64encode(backup_data.encode("utf-8")).decode("utf-8")
        }
        if sha: data["sha"] = sha
        
        put_res = requests.put(url, headers=headers, json=data)
        if put_res.status_code in [200, 201]:
            if not silent: st.success("☁️ 记忆已成功备份到 GitHub！")
            return True
        else:
            if not silent: st.error(f"❌ 备份失败：{put_res.status_code}")
            return False
    except Exception as e:
        if not silent: st.error(f"❌ 备份出错：{e}")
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

# 🌟 记忆条数上限：超出上限的最早条目挪进归档文件，细节不丢、prompt 不变胖
def archive_overflow(entries):
    if len(entries) <= MEMORY_MAX_ENTRIES:
        return entries
    keep = entries[-MEMORY_MAX_ENTRIES:]
    moved = entries[:-MEMORY_MAX_ENTRIES]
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
    entries = archive_overflow(entries)
    if not entries:
        return core
    return core + "\n\n【长期记忆】：\n" + "\n".join(f"- {t}" for t in entries)

# 🌟 核心记忆逻辑：去序号、去重、清洗残渣
def auto_compress_memory(current_profile, new_memory=""):
    if "你现在的名字叫“司徒静秋”" not in current_profile:
        current_profile = DEFAULT_PROFILE + "\n" + current_profile

    clean = ""
    if new_memory:
        if new_memory.strip() in ["无", "没有", "无新记忆", "暂无"]:
            return current_profile

        clean = re.sub(r'^\s*(?:[-•·]|\d+[\.\、\)])\s*', '', new_memory).strip()
        clean = clean.replace("【长期记忆】", "").replace("长期记忆", "").strip()
        clean = sanitize_memory(clean).strip(" ：:")

        # 🌟 去重锁：新记忆和已有条目高度重合就不再追加
        for line in parse_memory_entries(current_profile):
            if clean in line or (len(clean) > 4 and line in clean):
                return current_profile

    return rebuild_profile(current_profile, clean)

def load_or_generate_diary():
    today = get_bj_time().strftime("%Y-%m-%d")
    if os.path.exists(DIARY_FILE):
        with open(DIARY_FILE, "r", encoding="utf-8") as f:
            data = f.read().split("\n", 1)
            if len(data) == 2 and data[0] == today:
                return data[1] 
    
    now = get_bj_time()
    time_context = now.strftime("%Y年%m月%d日 %H:%M")
    city = load_city() or "家里"
    weather = get_weather(city) if load_city() else "不知道外面天气如何"
    
    try:
        diary_prompt = f"""
        你是司徒静秋，一个20岁的年轻女孩，目前没有怀孕，也没有小孩。
        （注：这里的“宝宝”指的是你的男朋友，不是肚子里的孩子！）
        
        【当前环境信息】：
        - 时间：{time_context}
        - 地点：{city}
        - 天气：{weather}
        
        请写一篇60字以内的私人小日记，记录你今天的心情，或者对男朋友（宝宝）想说的话。
        要求：日记中必须自然地提及当前的时间或天气，不要像机器一样生硬地报天气。
        语气要温婉、傲娇、或者感慨生活小事。
        绝对禁止涉及怀孕、生子、带娃等家庭伦理剧情！
        """
        res = client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": diary_prompt}],
            max_tokens=100
        )
        diary_text = res.choices[0].message.content.strip()
    except:
        diary_text = "今天也在想你，不知道你有没有好好吃饭呢……"
        
    with open(DIARY_FILE, "w", encoding="utf-8") as f:
        f.write(f"{today}\n{diary_text}")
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

# ================= 6. 页面初始化与UI注入 =================
st.set_page_config(page_title="专属恋人", page_icon="📖", layout="centered")

# ================= 6.1 启动自检：缺什么当场说清楚，而不是等点到功能才崩 =================
def startup_issues():
    issues = []
    if edge_tts is None:
        issues.append("缺少依赖 **edge-tts** → 语音功能已停用，文字聊天照常。修复：requirements.txt 里加一行 `edge-tts`。")
    if nest_asyncio is None:
        issues.append("缺少依赖 **nest-asyncio** → 语音合成可能报错。修复：requirements.txt 里加一行 `nest-asyncio`。")
    if client_vision is None:
        issues.append("未配置 **ZHIPU_API_KEY** → “发照片给她看”已停用，其余功能正常。")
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
    #MainMenu {visibility: hidden;} footer {visibility: hidden;} header {visibility: hidden;}
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"], [data-testid="stBottom"] {
        background: linear-gradient(135deg, #e0c3fc 0%, #8ec5fc 100%) !important;
        background-attachment: fixed !important;
    }
    [data-testid="stChatMessage"] {
        background-color: rgba(255, 255, 255, 0.65) !important;
        backdrop-filter: blur(12px) !important;
        border-radius: 15px !important;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05) !important;
        border: 1px solid rgba(255, 255, 255, 0.4) !important;
        margin-bottom: 10px !important;
    }
    [data-testid="stChatInput"] {
        background-color: rgba(255, 255, 255, 0.98) !important; 
        border: 2px solid #e0c3fc !important; 
        border-radius: 20px !important;
    }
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

disable_auto = st.session_state.disable_auto

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "system", "content": load_profile()}] + load_memory()
    if len(st.session_state.messages) == 1: 
        hour = get_bj_time().hour
        if 6 <= hour < 10:
            st.session_state.messages.append({"role": "assistant", "content": "（微微一笑）早安……\n今天也要顺心如意呀~"})
        elif 23 <= hour or hour < 1:
            st.session_state.messages.append({"role": "assistant", "content": "（轻轻放下书）夜深了……\n宝宝，该歇息了。"})
            
if "last_interaction" not in st.session_state: st.session_state.last_interaction = time.time() 
if "proactive_busy" not in st.session_state: st.session_state.proactive_busy = False
if "affection" not in st.session_state: st.session_state.affection = load_affection()
if "playing_game" not in st.session_state: st.session_state.playing_game = False 
if "user_msg_count" not in st.session_state: st.session_state.user_msg_count = 0 
if "history_page" not in st.session_state: st.session_state.history_page = 0

st.title("📖 专属恋人 司徒静秋")

current_bj_time = get_bj_time().strftime("%Y年%m月%d日 %H:%M:%S")
current_city = load_city() if load_city() else "未设置"
st.caption(f"🕒 当前北京时间：{current_bj_time}  |  📍 你的城市：{current_city}")

aff = st.session_state.affection
if aff >= 80: status_text = "💖 情意绵绵 (热恋期)"
elif aff >= 50: status_text = "❤️ 温婉相伴 (稳定期)"
elif aff >= 30: status_text = "💛 略有疏离 (平淡期)"
else: status_text = "💔 缘尽于此 (随时分手)"
st.progress(aff / 100, text=f"当前好感度：{aff}/100 ({status_text})")

# ================= 7. 侧边面板 =================
with st.expander("🧠 点击展开：面板与设置"):
    st.write("### 📖 她的私人日记")
    st.info(load_or_generate_diary())
    
    if st.button("🔄 强制重写今天的日记"):
        if os.path.exists(DIARY_FILE):
            os.remove(DIARY_FILE)
        st.rerun()
        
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
        auto_cloud_backup(st.session_state.messages)
        
    last_chat_time = st.session_state.messages[-1].get("time", "未知") if len(st.session_state.messages) > 1 else "暂无"
    last_chat_text = st.session_state.messages[-1]["content"] if len(st.session_state.messages) > 1 else "暂无"
    
    backup_data = json.dumps({
        "profile": load_profile(), 
        "chat": st.session_state.messages[1:],
        "affection": st.session_state.affection,
        "settings": load_settings(),
        "export_time": get_bj_time().strftime("%Y-%m-%d %H:%M:%S"),
        "last_chat_time": last_chat_time,
        "last_chat_text": last_chat_text
    }, ensure_ascii=False, indent=2)
    
    current_time = get_bj_time().strftime("%m%d_%H%M")
    st.download_button(label="⬇️ 下载记忆到本地", data=backup_data, file_name=f"yuan_memory_{current_time}.json", mime="application/json", width="stretch")

    st.write("---")
    
    st.write("### 🖼️ 图片上传中心")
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
            
    st.write("**📸 发送照片给她看**")
    if "chat_img_key" not in st.session_state:
        st.session_state.chat_img_key = str(uuid.uuid4())
        
    uploaded_img = st.file_uploader("选择一张图片发给她", type=["jpg", "jpeg", "png"], key=st.session_state.chat_img_key, label_visibility="collapsed")

    if uploaded_img is not None and client_vision:
        with st.spinner("司徒静秋正在看图片..."):
            try:
                img = Image.open(uploaded_img)
                img.thumbnail((800, 800)) 
                
                buffer = io.BytesIO()
                if img.mode in ("RGBA", "P"):
                    img = img.convert("RGB")
                img.save(buffer, format="JPEG", quality=80) 
                img_bytes = buffer.getvalue()
                img_b64 = base64.b64encode(img_bytes).decode("utf-8")
                
                vision_res = client_vision.chat.completions.create(
                    model="glm-4v-flash", 
                    messages=[
                        {"role": "user", "content": [
                            {"type": "text", "text": "你是司徒静秋，这是你男朋友（宝宝）发给你的图片。请用不超过20个字，以女友的口吻简短、傲娇或温柔地回应这张图的内容。"},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}}
                        ]}
                    ],
                    temperature=1.0
                )
                img_response = vision_res.choices[0].message.content
                
                now_str = get_bj_time().strftime("%m-%d %H:%M")
                st.session_state.messages.append({"role": "user", "content": "（发来了一张图片）", "time": now_str})
                
                chunks = [c.strip() for c in re.split(r'[|｜\n]', img_response) if c.strip()]
                if len(chunks) == 1: chunks = [img_response]
                
                for chunk in chunks:
                    audio_b64, dur = generate_audio_base64(chunk, load_voice())
                    new_msg = {"role": "assistant", "content": chunk, "time": now_str}
                    if audio_b64: new_msg["audio"] = audio_b64
                    st.session_state.messages.append(new_msg)
                
                save_memory(st.session_state.messages)
                st.session_state.chat_img_key = str(uuid.uuid4()) 
                st.rerun()
            except Exception as e:
                st.error(f"视觉模型报错：{e}")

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
    
    uploaded_file = st.file_uploader("上传 json 备份文件恢复记忆", type=["json"], key="memory_restore_upload")
    if uploaded_file is not None:
        try:
            data = json.load(uploaded_file)
            with open(PROFILE_FILE, "w", encoding="utf-8") as f: f.write(data["profile"])
            st.session_state.messages = [{"role": "system", "content": data["profile"]}] + data["chat"]
            
            if "affection" in data:
                st.session_state.affection = save_affection(data["affection"])

            if isinstance(data.get("settings"), dict):
                save_settings(**data["settings"])
                st.session_state.voice_enabled = bool(data["settings"].get("voice_enabled", st.session_state.voice_enabled))
                st.session_state.disable_auto = bool(data["settings"].get("disable_auto", st.session_state.disable_auto))

            save_memory(st.session_state.messages, merge=False); st.success("记忆与好感度恢复成功！"); time.sleep(1); st.rerun()
        except Exception: st.error("文件格式错误")

    st.write("---")
    _archived = archived_count()
    if _archived:
        st.caption(f"📦 另有 {_archived} 条更早的记忆已归档在 memory_archive.txt（不占用 prompt 长度）")
    current_profile_text = load_profile()
    new_profile_text = st.text_area("当前人设 (修改后点击保存)", value=current_profile_text, height=350, key="profile_editor")
    if st.button("保存设定"):
        with open(PROFILE_FILE, "w", encoding="utf-8") as f: f.write(new_profile_text)
        st.session_state.messages[0]["content"] = new_profile_text
        st.success("设定已保存！")
        
    if st.button("🧹 清空所有记忆（分手）"):
        st.session_state.messages = [{"role": "system", "content": current_profile_text}]
        save_memory([]); st.session_state.affection = 50; save_affection(50)
        if os.path.exists(DIARY_FILE):
            os.remove(DIARY_FILE)
        st.rerun()

# ================= 8. 聊天与智能感知核心 =================
def run_chat():
    current_avatar = load_avatar()
    current_user_avatar = load_user_avatar()
    
    display_msgs = st.session_state.messages[-15:] if len(st.session_state.messages) > 15 else st.session_state.messages
    latest_idx = len(st.session_state.messages) - 1

    for idx, msg in enumerate(display_msgs):
        if msg["role"] != "system":
            avatar_to_use = current_avatar if msg["role"] == "assistant" else current_user_avatar
            with st.chat_message(msg["role"], avatar=avatar_to_use):
                if "time" in msg:
                    st.caption(f"🕒 {msg['time']}")
                
                st.markdown(msg["content"])
                if st.session_state.voice_enabled and msg.get("audio"):
                    global_idx = len(st.session_state.messages) - len(display_msgs) + idx
                    if global_idx > latest_idx - 3:
                        audio_html = f"""
                        <div style="background-color: #95ec69; padding: 5px 10px; border-radius: 20px; width: fit-content; max-width: 80%; display: flex; align-items: center; margin-top: 5px;">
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
    
    if hour >= 23 or hour < 5: sys_prompt += "\n【深夜警告】：深夜了！温声细语地哄宝宝去睡觉。"
    
    user_city = load_city()
    weather_info = ""  
    if user_city: weather_info = get_weather(user_city)
    if weather_info: sys_prompt += f"\n【天气感知】：{weather_info}。最多提1次，禁止复读！"
            
    st.session_state.messages[0]["content"] = sys_prompt

    quota = load_quota()
    current_time_val = time.time()
    if current_time_val - st.session_state.last_interaction > 300 and not st.session_state.proactive_busy:
        st.session_state.last_interaction = current_time_val
        st.session_state.proactive_busy = True
        
        if not (1 <= hour < 6) and quota < 200:
            trigger_prompt = f"【系统指令：⚠️ 现在的现实时间是 {time_str}，已经不是深夜了！请根据当前时间主动找宝宝聊一句。绝对禁止再提'睡觉'、'晚安'，除非现在是深夜。必须分成2到3句极短的短语，用标点符号隔开！】"
            
            context_messages = st.session_state.messages[:1] + st.session_state.messages[-60:] 
            temp_messages = context_messages + [{"role": "user", "content": trigger_prompt}]
            try:
                response = client.chat.completions.create(model="deepseek-chat", messages=temp_messages, temperature=1.0, max_tokens=40)
                proactive_msg = response.choices[0].message.content
                
                chunks = [c.strip() for c in re.split(r'[|｜\n]', proactive_msg) if c.strip()]
                now_str = get_bj_time().strftime("%m-%d %H:%M")
                for chunk in chunks:
                    audio_b64, dur = generate_audio_base64(chunk, load_voice())
                    new_msg = {"role": "assistant", "content": chunk, "time": now_str}
                    if audio_b64: new_msg["audio"] = audio_b64
                    st.session_state.messages.append(new_msg)
                    save_memory(st.session_state.messages)
                    
                save_quota(quota + 1) 
            except Exception: 
                pass
        st.session_state.proactive_busy = False
        st.rerun() 

    if prompt := st.chat_input("给 司徒静秋 发消息..."):
        st.session_state.last_interaction = time.time()
        st.session_state.proactive_busy = False
        
        st.session_state.user_msg_count += 1
        
        jealous_words = ["美女", "别的女生", "迪丽热巴", "杨幂", "刘亦菲", "前女友", "小姑娘"]
        is_jealous = any(word in prompt for word in jealous_words)
        if is_jealous:
            aff = st.session_state.affection - 10
            st.session_state.affection = save_affection(aff)
            st.toast("💢 司徒静秋吃醋了！好感度 -10", icon="😡")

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
                    context_messages = st.session_state.messages[:1] + st.session_state.messages[-100:]
                    if is_jealous:
                        context_messages.append({"role": "system", "content": "【极度警告】：宝宝刚刚夸了别的女人！你现在极度吃醋，必须阴阳怪气地怼他，让他马上哄你！"})

                    response = client.chat.completions.create(model="deepseek-chat", messages=context_messages, temperature=1.0, stream=True, max_tokens=120)
                    
                    for chunk in response:
                        if chunk.choices[0].delta.content:
                            full_response += chunk.choices[0].delta.content
                            message_placeholder.markdown(full_response + "▌")
                    
                    if not full_response: full_response = "（垂眸）我有些累了……"
                    
                    chunks = [c.strip() for c in re.split(r'[|｜\n]', full_response) if c.strip()]
                    if len(chunks) == 1:
                        chunks = [c.strip() for c in re.split(r'(?<=[。？！?!])', full_response) if c.strip()]
                    
                    valid_chunks = []
                    for c in chunks:
                        text_only = re.sub(r'[\(（].*?[\)）]', '', c).strip()
                        if len(text_only) >= 3 or "“" in c or "”" in c:
                            valid_chunks.append(c)
                    
                    if not valid_chunks: valid_chunks = ["（微微低头）你刚才说什么？"]
                    
                    message_placeholder.empty()
                    
                    for chunk in valid_chunks:
                        audio_base64, duration = generate_audio_base64(chunk, load_voice())
                        new_msg = {"role": "assistant", "content": chunk, "time": now_str}
                        if audio_base64: new_msg["audio"] = audio_base64
                        st.session_state.messages.append(new_msg)

                    # 🌟 落盘时会把其他标签页新写的内容并进来，这里同步回当前页面
                    _merged = save_memory(st.session_state.messages)
                    if _merged and len(_merged) != len(st.session_state.messages) - 1:
                        st.session_state.messages = st.session_state.messages[:1] + _merged

                    # 🌟 核心修复：只截取最近 10 条聊天记录给模型看，防止它把旧事当成新事
                    if st.session_state.user_msg_count % 4 == 0:
                        recent_context = st.session_state.messages[:1] + st.session_state.messages[-10:]
                        
                        learn_prompt = """
                        请阅读最近这十句聊天记录，提取【绝对具体的核心事件或名字】作为记忆。
                        【死命令】：
                        1. 绝对禁止出现任何全名，你自己就是“司徒静秋”，对方就是“宝宝”。
                        2. 必须是一个完整句子：谁做了什么、或约定了什么，禁止只写片段。
                        3. 禁止使用“宝宝想听”、“宝宝觉得”这种没有实质内容的废话！
                        4. 如果最近这几句话里，没有发生什么【全新的、之前没做过的事】，请直接输出“无”。
                        5. 只输出一句话，不要带序号。
                        """
                        temp_messages = recent_context + [{"role": "user", "content": learn_prompt}]
                        learn_response = client.chat.completions.create(model="deepseek-chat", messages=temp_messages, temperature=0.7, max_tokens=60)
                        new_memory = learn_response.choices[0].message.content.strip()
                        
                        if new_memory and len(new_memory) > 2:
                            updated_profile = auto_compress_memory(current_profile, new_memory) 
                            # 如果 memory 发生了变化，才保存并刷新
                            if updated_profile != current_profile:
                                with open(PROFILE_FILE, "w", encoding="utf-8") as f: f.write(updated_profile)
                                st.toast("💾 记忆更新成功！", icon="📖")
                                st.rerun() 
                                
                except Exception as e:
                    if len(st.session_state.messages) > 1 and st.session_state.messages[-1]["role"] == "user":
                        st.session_state.messages.pop() 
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
