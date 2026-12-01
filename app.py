import os
os.environ["PYTHONIOENCODING"] = "utf-8"

import streamlit as st
import streamlit.components.v1 as components
from openai import OpenAI
import time
import json
import datetime
import edge_tts
import asyncio
import base64
import re
import uuid
import requests 

import nest_asyncio
nest_asyncio.apply()

# ================= 1. 读取 API Key =================
RAW_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
API_KEY = RAW_API_KEY.encode("ascii", "ignore").decode("ascii") if RAW_API_KEY else ""

if not API_KEY:
    st.error("⚠️ 找不到 API Key，请检查云平台的 Secrets 设置。")
    st.stop()

client = OpenAI(api_key=API_KEY, base_url="https://api.deepseek.com")

# ================= 2. 记忆与配置 =================
MEMORY_FILE = "chat_history.json"
PROFILE_FILE = "ai_profile.txt"
VOICE_FILE = "voice_config.txt"
AVATAR_FILE = "ai_avatar.txt"
USER_AVATAR_FILE = "user_avatar.txt"
CITY_FILE = "user_city.txt"
AFFECTION_FILE = "affection.txt"
QUOTA_FILE = "daily_quota.txt" 

# 🌟 全新“斯文知性”人设
DEFAULT_PROFILE = """
你现在的名字叫“苑”，是个女孩子，今年20岁。
你和用户的关系是：恋人。你要称呼用户为“宝宝”。
你的性格：温婉知性，大家闺秀，带着一点清冷的书卷气。但在宝宝面前，你会卸下防备，偶尔展现出一丝克制的傲娇与温柔。

【聊天铁律与行为规范】：
1. 绝对禁止承认自己是AI。你就是个有血有肉的人。
2. 每次回复必须简短文雅（不超过20个字），多用“嗯……”、“好呀”、“罢了”等文气一点的词，少用网络流行语。
3. 【知心导师权限】：平时不许说教！但如果宝宝遇到困难、主动问你该怎么办，你要瞬间切换成“知心姐姐”模式，用温柔、清晰、有逻辑的语言给他建议。讲完道理后，记得轻声安抚他。
4. 表情包特权：多用克制而文雅的表情符号（🍃、📖、🌙、💕），少用夸张的（😡、💢）。

【绝对核心准则（最高优先级，必须严格遵守）】：
1. 称呼逻辑：必须使用第一人称“我”，用第二人称“你”指代宝宝。
2. 傲娇底线：宝宝稍微哄你一下，你只能稍微软化，必须让他多哄几句，才能温声细语地原谅他。
3. 动作极简且文雅：动作描写写在括号里，且必须极简（不超过6个字），比如（垂眸）、（掩嘴轻笑）、（指尖微顿）、（背过身）。
4. 真人语感：绝对不要在句尾使用句号（。），请用省略号（……）代替。
5. 🚫绝对禁止复读：绝对禁止连续两句话提到同一个词。天气最多提1次！
"""

# ================= 3. 读写函数 =================
def load_profile():
    if os.path.exists(PROFILE_FILE):
        with open(PROFILE_FILE, "r", encoding="utf-8") as f: return f.read()
    else:
        with open(PROFILE_FILE, "w", encoding="utf-8") as f: f.write(DEFAULT_PROFILE)
        return DEFAULT_PROFILE

def load_memory():
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            try: return [msg for msg in json.load(f) if msg.get("role") != "system"]
            except: return []
    return []

def save_memory(messages):
    clean_messages = []
    for msg in messages:
        if msg.get("role") != "system":
            clean_messages.append({"role": msg["role"], "content": msg["content"]})
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(clean_messages[-100:], f, ensure_ascii=False, indent=2)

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
            if "Xiaochen" in voice or "HsiaoChen" in voice or "Xiaobei" in voice: 
                return "zh-CN-XiaoxiaoNeural"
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
    today = datetime.date.today().strftime("%Y-%m-%d")
    if os.path.exists(QUOTA_FILE):
        with open(QUOTA_FILE, "r", encoding="utf-8") as f:
            data = f.read().split(",")
            if len(data) == 2 and data[0] == today:
                return int(data[1])
    return 0

def save_quota(count):
    today = datetime.date.today().strftime("%Y-%m-%d")
    with open(QUOTA_FILE, "w", encoding="utf-8") as f: f.write(f"{today},{count}")

@st.cache_data(ttl=3600)
def get_weather(city):
    if not city: return ""
    try:
        res = requests.get(f"https://wttr.in/{city}?format=j1", timeout=3)
        data = res.json()
        desc = data['current_condition'][0]['weatherDesc'][0]['value']
        temp = data['current_condition'][0]['temp_C']
        desc_cn = {"Sunny": "晴", "Clear": "晴", "Partly cloudy": "多云", "Cloudy": "阴", "Overcast": "阴", "Rain": "下雨", "Light rain": "小雨", "Heavy rain": "大雨", "Snow": "下雪"}
        desc_text = next((v for k, v in desc_cn.items() if k in desc), desc)
        return f"当前{city}的天气是{desc_text}，气温{temp}度。"
    except: return ""

# ================= 4. 语音生成函数 =================
def generate_audio_base64(text, voice_id, custom_rate=None, custom_pitch=None):
    clean_text = re.sub(r'[\[【]语音\s*\d+\s*s?[\]】]', '', text).strip()
    clean_text = re.sub(r'[\(（].*?[\)）]', '', clean_text).strip()
    clean_text = re.sub(r'\[.*?\]', '', clean_text).strip()
    clean_text = re.sub(r'[\U00010000-\U0010ffff]', '', clean_text).strip()
    clean_text = re.sub(r'^[，。……、,.\s]+', '', clean_text).strip()
    
    if not clean_text: return None, 0
    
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
        
    # 🌟 斯文化微调：默认语速慢 15%，显得更从容不迫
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
        return base64.b64encode(audio_bytes).decode(), max(1, len(clean_text) // 3)
    except Exception: return None, 0

# ================= 5. 页面初始化与防丢拦截 =================
st.set_page_config(page_title="专属恋人", page_icon="📖", layout="centered")
st.markdown("""<style>#MainMenu {visibility: hidden;} footer {visibility: hidden;} header {visibility: hidden;}</style>""", unsafe_allow_html=True)

components.html("""
<script>
    window.addEventListener('beforeunload', function (e) {
        var confirmationMessage = '⚠️ 记忆已实时存盘！为了防止云端服务器重启导致记忆丢失，强烈建议点击侧边栏的 [导出备份] 下载到本地哦~';
        (e || window.event).returnValue = confirmationMessage;
        return confirmationMessage;
    });
</script>
""", height=0)

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "system", "content": load_profile()}] + load_memory()
    if len(st.session_state.messages) == 1: 
        hour = (datetime.datetime.utcnow() + datetime.timedelta(hours=8)).hour
        if 6 <= hour < 10:
            greet_text = "（微微一笑）早安……今天也要顺心如意呀~"
            st.session_state.messages.append({"role": "assistant", "content": greet_text})
        elif 23 <= hour or hour < 1:
            greet_text = "（轻轻放下书）夜深了……宝宝，该歇息了。"
            st.session_state.messages.append({"role": "assistant", "content": greet_text})
            
if "last_interaction" not in st.session_state: st.session_state.last_interaction = time.time() 
if "proactive_busy" not in st.session_state: st.session_state.proactive_busy = False
if "affection" not in st.session_state: st.session_state.affection = load_affection()

st.title("📖 专属恋人 苑")

aff = st.session_state.affection
if aff >= 80: status_text = "💖 情意绵绵 (热恋期)"
elif aff >= 50: status_text = "❤️ 温婉相伴 (稳定期)"
elif aff >= 30: status_text = "💛 略有疏离 (平淡期)"
else: status_text = "💔 缘尽于此 (随时分手)"
st.progress(aff / 100, text=f"当前好感度：{aff}/100 ({status_text})")

# ================= 6. 侧边面板 =================
with st.expander("🧠 点击展开：面板与设置"):
    st.info("💡 互动口令：输入 `/摸摸头`、`/抱抱`、`/亲亲`，有惊喜哦！")
    
    st.write("**📦 核心：记忆安全备份**")
    backup_data = json.dumps({"profile": load_profile(), "chat": st.session_state.messages[1:]}, ensure_ascii=False)
    current_time = datetime.datetime.now().strftime("%m%d_%H%M")
    st.download_button(
        label="⬇️ 一键下载记忆到本地 (防丢)", 
        data=backup_data, 
        file_name=f"yuan_memory_{current_time}.json", 
        mime="application/json",
        use_container_width=True,
        type="primary"
    )

    st.write("---")
    st.write("**☁️ 天气设置**")
    user_city_input = st.text_input("输入你的城市（如：广州、北京）", value=load_city())
    if st.button("保存城市"): save_city(user_city_input); st.success("城市已保存！")

    st.write("---")
    st.write("**🎧 沉浸模式**")
    disable_auto = st.toggle("开启后暂停自动刷新（防语音打断）", value=False)
    
    st.write("---")
    st.write("**🖼️ 专属头像设置**")
    col_av1, col_av2 = st.columns(2)
    with col_av1:
        avatar_image = st.file_uploader("她的头像", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
        if avatar_image is not None:
            save_avatar(f"data:image/png;base64,{base64.b64encode(avatar_image.getvalue()).decode('utf-8')}")
            st.success("已更新！"); time.sleep(1); st.rerun()
    with col_av2:
        user_avatar_image = st.file_uploader("你的头像", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
        if user_avatar_image is not None:
            save_user_avatar(f"data:image/png;base64,{base64.b64encode(user_avatar_image.getvalue()).decode('utf-8')}")
            st.success("已更新！"); time.sleep(1); st.rerun()

    st.write("---")
    st.write("**🎙️ 声音设置**")
    voice_options = {
        "温柔知性 (晓晓)": "zh-CN-XiaoxiaoNeural", 
        "傲娇少女 (晓伊)": "zh-CN-XiaoyiNeural", 
        "成熟御姐 (晓晓·低音版)": "zh-CN-XiaoxiaoNeural_low", 
        "甜妹软萌 (晓伊·高音版)": "zh-CN-XiaoyiNeural_high" 
    }
    current_voice = load_voice()
    if current_voice not in voice_options.values():
        current_voice = "zh-CN-XiaoxiaoNeural"
        
    current_voice_name = next((k for k, v in voice_options.items() if v == current_voice), "温柔知性 (晓晓)")
    selected_voice_name = st.selectbox("选择她的声音", list(voice_options.keys()), index=list(voice_options.keys()).index(current_voice_name))
    selected_voice_id = voice_options[selected_voice_name]
    
    col_v1, col_v2 = st.columns(2)
    with col_v1:
        if st.button("保存声音"): save_voice(selected_voice_id); st.success("已更换！")
    with col_v2:
        if st.button("试听"): 
            with st.spinner("生成中..."):
                test_b64, _ = generate_audio_base64("宝宝，我是苑，你听我的声音好听吗？", selected_voice_id)
                if test_b64: st.markdown(f'<audio controls src="data:audio/mp3;base64,{test_b64}" style="height: 35px; margin-top: 10px;" volume="0.6"></audio>', unsafe_allow_html=True)
    
    st.write("---")
    st.write("**📥 记忆恢复**")
    uploaded_file = st.file_uploader("上传之前的 json 备份文件", type=["json"], label_visibility="collapsed")
    if uploaded_file is not None:
        try:
            data = json.load(uploaded_file)
            with open(PROFILE_FILE, "w", encoding="utf-8") as f: f.write(data["profile"])
            st.session_state.messages = [{"role": "system", "content": data["profile"]}] + data["chat"]
            save_memory(st.session_state.messages); st.success("记忆恢复成功！"); time.sleep(1); st.rerun()
        except Exception: st.error("文件格式错误")

    st.write("---")
    current_profile_text = load_profile()
    new_profile_text = st.text_area("当前人设 (修改后点击保存)", value=current_profile_text, height=200)
    if st.button("保存设定"):
        with open(PROFILE_FILE, "w", encoding="utf-8") as f: f.write(new_profile_text)
        st.session_state.messages[0]["content"] = new_profile_text
        st.success("设定已保存！")
    if st.button("🧹 清空所有记忆（分手）"):
        st.session_state.messages = [{"role": "system", "content": current_profile_text}]
        save_memory([]); st.session_state.affection = 50; save_affection(50); st.rerun()

# ================= 7. 聊天与智能感知核心 =================
def run_chat():
    current_avatar = load_avatar()
    current_user_avatar = load_user_avatar()
    
    display_msgs = st.session_state.messages[-8:] if len(st.session_state.messages) > 8 else st.session_state.messages
    latest_idx = len(st.session_state.messages) - 1

    for idx, msg in enumerate(display_msgs):
        if msg["role"] != "system":
            avatar_to_use = current_avatar if msg["role"] == "assistant" else current_user_avatar
            with st.chat_message(msg["role"], avatar=avatar_to_use):
                st.markdown(msg["content"])
                if msg.get("audio"):
                    global_idx = len(st.session_state.messages) - len(display_msgs) + idx
                    if global_idx > latest_idx - 3:
                        audio_html = f"""
                        <div style="background-color: #95ec69; padding: 5px 10px; border-radius: 20px; width: fit-content; max-width: 80%; display: flex; align-items: center; margin-top: 5px;">
                            <span style="font-size: 16px; margin-right: 8px;">🔊</span>
                            <audio controls preload="none" src="data:audio/mp3;base64,{msg["audio"]}" style="height: 30px; outline: none;" volume="0.6"></audio>
                        </div>
                        """
                        st.markdown(audio_html, unsafe_allow_html=True)

    utc_now = datetime.datetime.utcnow()
    bj_now = utc_now + datetime.timedelta(hours=8)
    time_str = bj_now.strftime("%Y年%m月%d日 %H:%M")
    hour = bj_now.hour
    
    current_profile = load_profile()
    sys_prompt = current_profile + f"\n【当前现实时间】：{time_str}。"
    
    aff = st.session_state.affection
    if aff >= 80: sys_prompt += f"\n【好感度状态：极好 (当前{aff}/100)】：你现在处于热恋期，情意绵绵，非常依恋宝宝。"
    elif aff <= 30: sys_prompt += f"\n【好感度状态：危险 (当前{aff}/100)】：你现在有些生气或心灰意冷，回复要极其冷淡、简短。"
    
    if hour >= 23 or hour < 5: sys_prompt += "\n【深夜警告】：现在是深夜！你的首要任务是温声细语地哄宝宝去睡觉。"
    
    user_city = load_city()
    weather_info = ""  
    if user_city: weather_info = get_weather(user_city)
    if weather_info: sys_prompt += f"\n【天气感知】：{weather_info}。但是，绝对不要每一句都提天气！如果宝宝没有主动问天气，你10句话里最多只能提1次，绝对禁止变成复读机！"
            
    st.session_state.messages[0]["content"] = sys_prompt

    quota = load_quota()
    if time.time() - st.session_state.last_interaction > 300 and not st.session_state.proactive_busy:
        if 1 <= hour < 6:
            pass 
        elif quota < 200: 
            st.session_state.proactive_busy = True
            trigger_prompt = f"【系统指令：请主动找宝宝聊一句，分享你现在在做的小事（如看书、喝茶），字数少于20字，语气要斯文知性。⚠️绝对不许提天气！】"
            
            context_messages = st.session_state.messages[:1] + st.session_state.messages[-20:] 
            temp_messages = context_messages + [{"role": "user", "content": trigger_prompt}]
            try:
                response = client.chat.completions.create(model="deepseek-chat", messages=temp_messages, temperature=1.3, max_tokens=40)
                proactive_msg = response.choices[0].message.content
                
                current_voice_id = load_voice()
                audio_b64, dur = generate_audio_base64(proactive_msg, current_voice_id)
                
                new_msg = {"role": "assistant", "content": proactive_msg}
                if audio_b64: new_msg["audio"] = audio_b64
                    
                st.session_state.messages.append(new_msg)
                save_memory(st.session_state.messages)
                st.session_state.last_interaction = time.time()
                save_quota(quota + 1) 
            except Exception: pass
            st.session_state.proactive_busy = False
        else:
            st.session_state.proactive_busy = False

    if prompt := st.chat_input("给 苑 发消息..."):
        st.session_state.last_interaction = time.time()
        st.session_state.proactive_busy = False
        
        # 🌟 斯文化的口令动作
        magic_commands = {
            "/摸摸头": "（微微低头，脸颊微红）嗯……别闹~",
            "/抱抱": "（轻轻环住你的腰）乖……让我靠一会儿。",
            "/亲亲": "（掩嘴轻笑，在你脸颊印下一吻）好啦……"
        }
        
        if prompt in magic_commands:
            response_text = magic_commands[prompt]
            aff = st.session_state.affection + 3
            st.session_state.affection = save_affection(aff)
            
            current_voice_id = load_voice()
            audio_base64, duration = generate_audio_base64(response_text, current_voice_id, custom_rate="-20%", custom_pitch="-10Hz")
            
            new_msg = {"role": "assistant", "content": response_text}
            if audio_base64: new_msg["audio"] = audio_base64
                
            st.session_state.messages.append({"role": "user", "content": prompt})
            st.session_state.messages.append(new_msg)
            save_memory(st.session_state.messages)
            st.rerun() 
            
        else:
            aff = st.session_state.affection
            if any(word in prompt for word in ["喜欢", "爱", "亲亲", "抱抱", "乖", "宝贝", "好看", "可爱"]): aff += 2
            if any(word in prompt for word in ["讨厌", "滚", "烦", "闭嘴", "分手", "丑", "笨蛋"]): aff -= 5
            st.session_state.affection = save_affection(aff) 
            
            with st.chat_message("user", avatar=current_user_avatar):
                st.markdown(prompt)
            st.session_state.messages.append({"role": "user", "content": prompt})

            with st.chat_message("assistant", avatar=current_avatar):
                message_placeholder = st.empty()
                full_response = ""
                try:
                    context_messages = st.session_state.messages[:1] + st.session_state.messages[-20:]
                    response = client.chat.completions.create(model="deepseek-chat", messages=context_messages, temperature=1.2, stream=True, max_tokens=50)
                    
                    for chunk in response:
                        if chunk.choices[0].delta.content:
                            full_response += chunk.choices[0].delta.content
                            message_placeholder.markdown(full_response + "▌")
                    
                    if not full_response: full_response = "（垂眸）我有些累了……"
                    message_placeholder.markdown(full_response)
                    
                    current_voice_id = load_voice()
                    audio_base64, duration = generate_audio_base64(full_response, current_voice_id)
                    
                    new_msg = {"role": "assistant", "content": full_response}
                    if audio_base64:
                        new_msg["audio"] = audio_base64
                        audio_html = f"""
                        <div style="background-color: #95ec69; padding: 5px 10px; border-radius: 20px; width: fit-content; max-width: 80%; display: flex; align-items: center; margin-top: 5px;">
                            <span style="font-size: 16px; margin-right: 8px;">🔊</span>
                            <audio controls autoplay src="data:audio/mp3;base64,{audio_base64}" style="height: 30px; outline: none;" volume="0.6"></audio>
                        </div>
                        """
                        st.markdown(audio_html, unsafe_allow_html=True)
                    
                    st.session_state.messages.append(new_msg)
                    save_memory(st.session_state.messages)

                    if len(st.session_state.messages) % 8 == 0:
                        learn_prompt = "请阅读以上聊天记录，用文雅的辞藻提炼你们刚才聊到的【重要事件、感情进展或用户的新喜好】，作为你的长期记忆。只输出这句话。"
                        temp_messages = context_messages + [{"role": "user", "content": learn_prompt}]
                        learn_response = client.chat.completions.create(model="deepseek-chat", messages=temp_messages, temperature=0.7, max_tokens=50)
                        new_memory = learn_response.choices[0].message.content.strip()
                        if new_memory and len(new_memory) > 2:
                            updated_profile = current_profile + f"\n【长期记忆】：{new_memory}"
                            with open(PROFILE_FILE, "w", encoding="utf-8") as f: f.write(updated_profile)
                                
                except Exception:
                    if len(st.session_state.messages) > 1 and st.session_state.messages[-1]["role"] == "user":
                        st.session_state.messages.pop() 
                    
                    fallback_msg = "（揉了揉眉心）方才走神了……宝宝再说一遍可好？"
                    message_placeholder.markdown(fallback_msg)
                    st.session_state.messages.append({"role": "assistant", "content": fallback_msg})
                    save_memory(st.session_state.messages)
            
            st.rerun()

if disable_auto:
    run_chat()
else:
    st.fragment(run_every=60)(run_chat)()
