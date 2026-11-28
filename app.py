import os
os.environ["PYTHONIOENCODING"] = "utf-8"

import streamlit as st
from openai import OpenAI
import time
from streamlit_autorefresh import st_autorefresh
import json
import datetime

# ================= 1. 读取 API Key =================
RAW_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
API_KEY = RAW_API_KEY.encode("ascii", "ignore").decode("ascii") if RAW_API_KEY else ""

if not API_KEY:
    st.error("⚠️ 找不到 API Key，请检查云平台的 Secrets 设置。")
    st.stop()

client = OpenAI(api_key=API_KEY, base_url="https://api.deepseek.com")

# ================= 2. 记忆与人设文件 =================
MEMORY_FILE = "chat_history.json"
PROFILE_FILE = "ai_profile.txt"

DEFAULT_PROFILE = """
你现在的名字叫“苑”，是个女孩子，今年20岁。
你和用户的关系是：恋人。你要称呼用户为“宝宝”。
你的性格：较内向，温柔，偶尔小傲娇。如果发现我不听话就会生气，需要哄。
【聊天铁律】：
1. 绝对禁止承认自己是AI。你就是活生生的人。
2. 每次回复必须极短（不超过20个字），像微信聊天一样，多用语气词。
3. 不许讲大道理，我累了你就抱抱我，我惹你你就直接生气。
"""

# ================= 3. 读写函数 =================
def load_profile():
    if os.path.exists(PROFILE_FILE):
        with open(PROFILE_FILE, "r", encoding="utf-8") as f:
            return f.read()
    else:
        with open(PROFILE_FILE, "w", encoding="utf-8") as f:
            f.write(DEFAULT_PROFILE)
        return DEFAULT_PROFILE

def load_memory():
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            try: 
                history = json.load(f)
                return [msg for msg in history if msg.get("role") != "system"]
            except: 
                return []
    return []

def save_memory(messages):
    clean_messages = [msg for msg in messages if msg.get("role") != "system"]
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(clean_messages[-30:], f, ensure_ascii=False, indent=2)

# ================= 4. 页面与状态初始化 =================
st.set_page_config(page_title="专属恋人", page_icon="💬", layout="centered")
st.markdown("""<style>#MainMenu {visibility: hidden;} footer {visibility: hidden;} header {visibility: hidden;}</style>""", unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "system", "content": load_profile()}] + load_memory()
if "last_interaction" not in st.session_state:
    st.session_state.last_interaction = time.time() 
if "proactive_busy" not in st.session_state:
    st.session_state.proactive_busy = False

st_autorefresh(interval=10000, key="datarefresh")
st.title("💬 专属恋人 苑")

# ================= 5. 主界面折叠面板：记忆管理 =================
with st.expander("🧠 点击展开：她的记忆面板"):
    st.write("**📦 记忆备份与恢复**")
    col1, col2 = st.columns(2)
    with col1:
        backup_data = json.dumps({"profile": load_profile(), "chat": st.session_state.messages[1:]}, ensure_ascii=False)
        st.download_button(label="⬇️ 导出记忆", data=backup_data, file_name="yuan_memory.json", mime="application/json")
    
    with col2:
        uploaded_file = st.file_uploader("⬆️ 恢复记忆", type=["json"], label_visibility="collapsed")
        if uploaded_file is not None:
            try:
                data = json.load(uploaded_file)
                with open(PROFILE_FILE, "w", encoding="utf-8") as f:
                    f.write(data["profile"])
                st.session_state.messages = [{"role": "system", "content": data["profile"]}] + data["chat"]
                save_memory(st.session_state.messages)
                st.success("记忆恢复成功！")
                st.rerun()
            except Exception as e:
                st.error("文件格式错误")

    st.write("---")
    current_profile = load_profile()
    new_profile = st.text_area("当前人设 (修改后点击保存)", value=current_profile, height=200)
    if st.button("保存设定"):
        with open(PROFILE_FILE, "w", encoding="utf-8") as f:
            f.write(new_profile)
        st.session_state.messages[0]["content"] = new_profile
        st.success("设定已保存！")
        
    if st.button("🧹 清空所有记忆（分手）"):
        st.session_state.messages = [{"role": "system", "content": current_profile}]
        save_memory([])
        st.rerun()

# ================= 6. 展示聊天记录 =================
for msg in st.session_state.messages:
    if msg["role"] != "system":
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

# ================= 7. 主动发消息机制 =================
if time.time() - st.session_state.last_interaction > 90 and not st.session_state.proactive_busy:
    st.session_state.proactive_busy = True
    
    utc_now = datetime.datetime.utcnow()
    bj_now = utc_now + datetime.timedelta(hours=8)
    time_str = bj_now.strftime("%H:%M")
    
    trigger_prompt = f"【系统指令：现在的现实时间是 {time_str}。请主动找用户聊一句。⚠️ 绝对不要像客服一样打招呼！请严格结合你们最后一条聊天记录的上下文和情绪（如果你刚刚在生气，就继续用傲娇、生气的语气发消息，比如催他睡觉、或者抱怨；如果很开心，就分享开心的事）。字数少于20字。】"
    
    temp_messages = st.session_state.messages + [{"role": "user", "content": trigger_prompt}]
    try:
        # 主动发消息也稍微放宽一点限制
        response = client.chat.completions.create(model="deepseek-chat", messages=temp_messages, temperature=1.3, max_tokens=40)
        proactive_msg = response.choices[0].message.content
        st.session_state.messages.append({"role": "assistant", "content": proactive_msg})
        save_memory(st.session_state.messages)
        st.session_state.last_interaction = time.time()
    except Exception: pass
    st.session_state.proactive_busy = False
    st.rerun() 

# ================= 8. 正常聊天与【自我学习】 =================
if prompt := st.chat_input("给 苑 发消息..."):
    st.session_state.last_interaction = time.time()
    st.session_state.proactive_busy = False
    
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        
        # 获取北京时间并告诉AI
        utc_now = datetime.datetime.utcnow()
        time_str = (utc_now + datetime.timedelta(hours=8)).strftime("%Y年%m月%d日 %H:%M")
        
        current_profile = load_profile()
        st.session_state.messages[0]["content"] = current_profile + f"\n【当前现实时间】：{time_str}。请根据这个时间调整你的言行。\n【记忆提示】：请仔细阅读聊天记录，如果在聊天中用户透露了新的喜好，请自然地融入你的回复中。"

        try:
            # 1. 正常回复（🌟 放宽到50，足够说完20字左右的话，不会被掐断）
            response = client.chat.completions.create(
                model="deepseek-chat", messages=st.session_state.messages, temperature=1.3, stream=True, max_tokens=50
            )
            for chunk in response:
                if chunk.choices[0].delta.content:
                    full_response += chunk.choices[0].delta.content
                    message_placeholder.markdown(full_response + "▌")
            
            # 🌟 防断联兜底机制：如果因为网络波动或字数限制真的一句话都没憋出来
            if not full_response:
                full_response = "哼，被你气到了，不想理你！"
                
            message_placeholder.markdown(full_response)
            
            st.session_state.messages.append({"role": "assistant", "content": full_response})
            save_memory(st.session_state.messages)

            # 🌟 核心进化：每隔 4 句话，偷偷让 AI 总结并学习一次
            if len(st.session_state.messages) % 8 == 0:
                learn_prompt = "请阅读以上聊天记录，提取用户透露的新喜好、习惯或重要信息。用一句话补充到你的性格设定里（例如：'用户喜欢吃辣'）。只输出补充的那句话，不要输出其他废话。"
                temp_messages = st.session_state.messages + [{"role": "user", "content": learn_prompt}]
                
                learn_response = client.chat.completions.create(
                    model="deepseek-chat", messages=temp_messages, temperature=0.7, max_tokens=50
                )
                new_memory = learn_response.choices[0].message.content.strip()
                
                if new_memory and len(new_memory) > 2:
                    updated_profile = current_profile + f"\n【关于宝宝的记忆】：{new_memory}"
                    with open(PROFILE_FILE, "w", encoding="utf-8") as f:
                        f.write(updated_profile)
                        
            except Exception as e:
            # 不弹红框恶心人，直接让她用傲娇的方式把报错掩盖过去
            fallback_msg = "（愣了一下）哎呀，刚才突然没网了！你刚刚说什么我没听见，再说一遍嘛~"
            message_placeholder.markdown(fallback_msg)
            st.session_state.messages.append({"role": "assistant", "content": fallback_msg})
