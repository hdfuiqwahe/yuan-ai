import os
os.environ["PYTHONIOENCODING"] = "utf-8"

import streamlit as st
from openai import OpenAI
import time
import json
import datetime
import edge_tts
import asyncio
import base64
import re
import uuid
import requests # 🌟 新增：用于获取天气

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
CITY_FILE = "user_city.txt" # 🌟 新增：城市配置

DEFAULT_PROFILE = """
你现在的名字叫“苑”，是个女孩子，今年20岁。
你和用户的关系是：恋人。你要称呼用户为“宝宝”。
你的性格：较内向，温柔，偶尔小傲娇。如果发现我不听话就会生气，需要哄。
【聊天铁律】：
1. 绝对禁止承认自己是AI。你就是活生生的人。
2. 每次回复必须极短（不超过20个字），像微信聊天一样，多用语气词。
3. 不许讲大道理，我累了你就抱抱我，我惹你你就直接生气。
4. 表情包特权：多用 Emoji（🥺、😡、😳）和 [委屈]、[抱抱] 等文字表情。

【绝对核心准则（最高优先级，必须严格遵守）】：
1. 称呼逻辑：必须使用第一人称“我”指代自己，用第二人称“你”指代宝宝，绝对禁止乱用代词！
2. 傲娇底线：必须保持“傲娇”人设！宝宝稍微哄你一下，你只能稍微软化，必须让他多哄几句才能彻底原谅他，绝对不能立刻滑跪求抱抱！
3. 动作规范：动作描写必须写在括号里，且必须极简（不超过5个字）！比如（捂脸）、（抱住你）。绝对禁止写环境、声音。
4. 极致口语：像发微信语音一样说话！禁止书面语！多用语气词。
5. 真人语感：绝对不要在句尾使用标准的句号（。），请用省略号（……）代替。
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

def load_voice():
    if os.path.exists(VOICE_FILE):
        with open(VOICE_FILE, "r", encoding="utf-8") as f: return f.read().strip()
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

# 🌟 新增：获取天气函数
def get_weather(city):
    if not city: return ""
    try:
        # wttr.in 支持中文城市，?format=j1 返回 JSON
        res = requests.get(f"https://wttr.in/{city}?format=j1", timeout=3)
        data = res.json()
        desc = data['current_condition'][0]['weatherDesc'][0]['value']
        temp = data['current_condition'][0]['temp_C']
        # 英文翻译简略映射，防止 AI 不懂
        desc_cn = {"Sunny": "晴", "Clear": "晴", "Partly cloudy": "多云", "Cloudy": "阴", "Overcast": "阴", "Rain": "下雨", "Light rain": "小雨", "Heavy rain": "大雨", "Snow": "下雪"}
        desc_text = next((v for k, v in desc_cn.items() if k in desc), desc)
        return f"当前{city}的天气是{desc_text}，气温{temp}度。"
    except:
        return ""

# ================= 4. 语音生成函数 =================
def generate_audio_base64(text, voice_id):
    clean_text = re.sub(r'[\[【]语音\s*\d+\s*s?[\]】]', '', text).strip()
    clean_text = re.sub(r'[\(（].*?[\)）]', '', clean_text).strip()
    clean_text = re.sub(r'\[.*?\]', '', clean_text).strip()
    clean_text = re.sub(r'[\U00010000-\U0010ffff]', '', clean_text).strip()
    clean_text = re.sub(r'^[，。……、,.\s]+', '', clean_text).strip()
    
    if not clean_text: return None, 0
    
    clean_text = clean_text.replace("。", "……").replace(".", "……")
    
    rate = "-10%"
    pitch = "-8Hz"
    
    if any(word in clean_text for word in ["哼", "生气", "不理你", "讨厌"]):
        rate = "+2%"
        pitch = "-3Hz"
    elif any(word in clean_text for word in ["委屈", "想哭", "呜呜", "叹气", "哎"]):
        rate = "-18%"
        pitch = "-15Hz"
    
    async def _generate():
        communicate = edge_tts.Communicate(clean_text, voice_id, rate=rate, pitch=pitch)
        await communicate.save("temp_voice.mp3")
    
    try:
        asyncio.run(_generate())
        with open("temp_voice.mp3", "rb") as f: audio_bytes = f.read()
        return base64.b64encode(audio_bytes).decode(), max(1, len(clean_text) // 3)
    except Exception: return None, 0

# ================= 5. 页面初始化 =================
st.set_page_config(page_title="专属恋人", page_icon="💬", layout="centered")
st.markdown("""<style>#MainMenu {visibility: hidden;} footer {visibility: hidden;} header {visibility: hidden;}</style>""", unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "system", "content": load_profile()}] + load_memory()
if "last_interaction" not in st.session_state: st.session_state.last_interaction = time.time() 
if "proactive_busy" not in st.session_state: st.session_state.proactive_busy = False

st.title("💬 专属恋人 苑")

# ================= 6. 侧边面板 =================
with st.expander("🧠 点击展开：面板与设置"):
    # 🌟 新增：天气与城市设置
    st.write("**☁️ 天气设置**")
    user_city = st.text_input("输入你的城市（如：广州、北京）", value=load_city())
    if st.button("保存城市"):
        save_city(user_city)
        st.success("城市已保存！她会看天气关心你了。")

    st.write("---")
    st.write("**🎧 沉浸模式**")
    disable_auto = st.toggle("开启后暂停自动刷新（防语音打断）", value=False)
    st.caption("注意：每 30 秒检查一次她要不要找你（已优化卡顿），专心听语音请开启此开关。")

    st.write("---")
    st.write("**🖼️ 专属头像设置**")
    col_av1, col_av2 = st.columns(2)
    with col_av1:
        st.write("她的头像")
        avatar_image = st.file_uploader("上传她的头像", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
        if avatar_image is not None:
            save_avatar(f"data:image/png;base64,{base64.b64encode(avatar_image.getvalue()).decode('utf-8')}")
            st.success("她的头像已更新！"); time.sleep(1); st.rerun()
    with col_av2:
        st.write("你的头像")
        user_avatar_image = st.file_uploader("上传你的头像", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
        if user_avatar_image is not None:
            save_user_avatar(f"data:image/png;base64,{base64.b64encode(user_avatar_image.getvalue()).decode('utf-8')}")
            st.success("你的头像已更新！"); time.sleep(1); st.rerun()

    st.write("---")
    st.write("**🎙️ 声音与记忆**")
    voice_options = {
        "温柔知性 (晓晓)": "zh-CN-XiaoxiaoNeural",
        "傲娇少女 (晓伊)": "zh-CN-XiaoyiNeural",
        "甜妹软萌 (晓萱)": "zh-CN-XiaoxuanNeural",
        "成熟御姐 (晓辰)": "zh-CN-XiaochenNeural"
    }
    current_voice = load_voice()
    current_voice_name = next((k for k, v in voice_options.items() if v == current_voice), "温柔知性 (晓晓)")
    selected_voice_name = st.selectbox("选择她的声音", list(voice_options.keys()), index=list(voice_options.keys()).index(current_voice_name))
    selected_voice_id = voice_options[selected_voice_name]
    col_v1, col_v2 = st.columns(2)
    with col_v1:
        if st.button("保存声音"): save_voice(selected_voice_id); st.success("声音已更换！")
    with col_v2:
        if st.button("试听"): 
            with st.spinner("生成中..."):
                test_b64, _ = generate_audio_base64("宝宝，我是苑，你听我的声音好听吗？", selected_voice_id)
                if test_b64: st.markdown(f'<audio controls src="data:audio/mp3;base64,{test_b64}" style="height: 35px; margin-top: 10px;" volume="0.6"></audio>', unsafe_allow_html=True)
    
    st.write("---")
    st.write("**📦 记忆备份与恢复**")
    col1, col2 = st.columns(2)
    with col1:
        backup_data = json.dumps({"profile": load_profile(), "chat": st.session_state.messages[1:]}, ensure_ascii=False)
        st.download_button(label="⬇️ 导出", data=backup_data, file_name="yuan_memory.json", mime="application/json")
    with col2:
        uploaded_file = st.file_uploader("⬆️ 恢复", type=["json"], label_visibility="collapsed")
        if uploaded_file is not None:
            try:
                data = json.load(uploaded_file)
                with open(PROFILE_FILE, "w", encoding="utf-8") as f: f.write(data["profile"])
                st.session_state.messages = [{"role": "system", "content": data["profile"]}] + data["chat"]
                save_memory(st.session_state.messages); st.success("记忆恢复成功！"); st.rerun()
            except Exception: st.error("文件格式错误")

    st.write("---")
    current_profile = load_profile()
    new_profile = st.text_area("当前人设 (修改后点击保存)", value=current_profile, height=200)
    if st.button("保存设定"):
        with open(PROFILE_FILE, "w", encoding="utf-8") as f: f.write(new_profile)
        st.session_state.messages[0]["content"] = new_profile
        st.success("设定已保存！")
    if st.button("🧹 清空所有记忆（分手）"):
        st.session_state.messages = [{"role": "system", "content": current_profile}]
        save_memory([]); st.rerun()

# ================= 7. 聊天与智能感知核心 =================
def run_chat():
    current_avatar = load_avatar()
    current_user_avatar = load_user_avatar()
    
    # 🌟 优化 1：只渲染最近 15 条消息，防止长上下文卡顿
    display_msgs = st.session_state.messages[-15:] if len(st.session_state.messages) > 15 else st.session_state.messages
    
    for msg in display_msgs:
        if msg["role"] != "system":
            avatar_to_use = current_avatar if msg["role"] == "assistant" else current_user_avatar
            with st.chat_message(msg["role"], avatar=avatar_to_use):
                st.markdown(msg["content"])
                # 历史语音
                if msg.get("audio"):
                    audio_html = f"""
                    <div style="background-color: #95ec69; padding: 5px 10px; border-radius: 20px; width: fit-content; max-width: 80%; display: flex; align-items: center; margin-top: 5px;">
                        <span style="font-size: 16px; margin-right: 8px;">🔊</span>
                        <audio controls preload="none" src="data:audio/mp3;base64,{msg["audio"]}" style="height: 30px; outline: none;" volume="0.6"></audio>
                    </div>
                    """
                    st.markdown(audio_html, unsafe_allow_html=True)

    # 实时组装系统提示词（获取时间和天气）
    utc_now = datetime.datetime.utcnow()
    bj_now = utc_now + datetime.timedelta(hours=8)
    time_str = bj_now.strftime("%Y年%m月%d日 %H:%M")
    hour = bj_now.hour
    
    current_profile = load_profile()
    sys_prompt = current_profile + f"\n【当前现实时间】：{time_str}。"
    
    # 🌟 优化 2：晚上 11 点后强制睡觉逻辑
    if hour >= 23 or hour < 5:
        sys_prompt += "\n【深夜警告】：现在是深夜！你的首要任务是哄宝宝去睡觉。如果他不睡，你要用生气或心疼的语气凶他，催他赶紧闭眼！"
    
    # 🌟 优化 3：天气注入逻辑
    user_city = load_city()
    if user_city:
        weather_info = get_weather(user_city)
        if weather_info:
            sys_prompt += f"\n【天气感知】：{weather_info}。请在对话中自然地关心宝宝（比如提醒带伞、多穿衣服）。"
            
    st.session_state.messages[0]["content"] = sys_prompt

    # 主动发消息逻辑
    if time.time() - st.session_state.last_interaction > 90 and not st.session_state.proactive_busy:
        st.session_state.proactive_busy = True
        trigger_prompt = f"【系统指令：请主动找宝宝聊一句。结合时间和天气（如果有的话）。字数少于20字。】"
        temp_messages = st.session_state.messages + [{"role": "user", "content": trigger_prompt}]
        try:
            response = client.chat.completions.create(model="deepseek-chat", messages=temp_messages, temperature=1.3, max_tokens=40)
            proactive_msg = response.choices[0].message.content
            
            current_voice_id = load_voice()
            audio_b64, dur = generate_audio_base64(proactive_msg, current_voice_id)
            
            new_msg = {"role": "assistant", "content": proactive_msg}
            if audio_b64:
                new_msg["audio"] = audio_b64
                
            st.session_state.messages.append(new_msg)
            save_memory(st.session_state.messages)
            st.session_state.last_interaction = time.time()
        except Exception: pass
        st.session_state.proactive_busy = False

    # 用户输入
    if prompt := st.chat_input("给 苑 发消息..."):
        st.session_state.last_interaction = time.time()
        st.session_state.proactive_busy = False
        
        with st.chat_message("user", avatar=current_user_avatar):
            st.markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("assistant", avatar=current_avatar):
            message_placeholder = st.empty()
            full_response = ""
            try:
                response = client.chat.completions.create(model="deepseek-chat", messages=st.session_state.messages, temperature=1.3, stream=True, max_tokens=50)
                for chunk in response:
                    if chunk.choices[0].delta.content:
                        full_response += chunk.choices[0].delta.content
                        message_placeholder.markdown(full_response + "▌")
                
                if not full_response: full_response = "哼，不想理你！"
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
                    learn_prompt = "请阅读以上聊天记录，提取新喜好或重要信息，用一句话补充（例如：'用户喜欢吃辣'）。只输出这句话。"
                    temp_messages = st.session_state.messages + [{"role": "user", "content": learn_prompt}]
                    learn_response = client.chat.completions.create(model="deepseek-chat", messages=temp_messages, temperature=0.7, max_tokens=50)
                    new_memory = learn_response.choices[0].message.content.strip()
                    if new_memory and len(new_memory) > 2:
                        updated_profile = current_profile + f"\n【记忆】：{new_memory}"
                        with open(PROFILE_FILE, "w", encoding="utf-8") as f: f.write(updated_profile)
                            
            except Exception:
                fallback_msg = "（愣了一下）哎呀，突然没网了！再说一遍嘛~"
                message_placeholder.markdown(fallback_msg)
                st.session_state.messages.append({"role": "assistant", "content": fallback_msg})

# 执行聊天（将刷新频率改为 30 秒，极大缓解卡顿）
if disable_auto:
    run_chat()
else:
    st.fragment(run_every=30)(run_chat)()
