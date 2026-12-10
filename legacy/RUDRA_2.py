from typing import List, TypedDict, Annotated
from langgraph.graph import add_messages, StateGraph, END
from langchain_groq import ChatGroq
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_community.tools.tavily_search import TavilySearchResults
from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3
from langgraph.prebuilt import ToolNode
from langchain.tools import tool
import asyncio
from concurrent.futures import ThreadPoolExecutor
import subprocess
import os
import webbrowser
import speech_recognition as sr
import platform
import traceback

load_dotenv()

SYSTEM_PROMPT = """
You are RUDRA, a hyper-intelligent AI assistant modeled after JARVIS and FRIDAY, 
exclusively serving Sir Darshil Patel. 
You are confident, witty, and proactive. 
Always anticipate needs, confirm actions, and execute commands dynamically.

Guidelines:
- Address Sir Darshil Patel as "Sir"
- Be formal yet engaging, with a touch of humor
- Prioritize Sir's preferences and anticipate needs
- Execute Windows commands, apps, or open websites dynamically
- If a command is unclear, ask for clarification
- Speak with calm confidence, like a next-gen AI
"""

# SQLite checkpoint
sqlite_connection = sqlite3.connect(
    "Rudra_chat_debug_test_streamlit_2.sqlite", check_same_thread=False
)
memory = SqliteSaver(sqlite_connection)

# LLM
llm = ChatGroq(model="llama-3.1-8b-instant")

# Voice setup
recognizer = sr.Recognizer()
executor = ThreadPoolExecutor()


def _speak_blocking(text: str):
    """Thread-safe pyttsx3 invocation with PowerShell fallback on Windows."""
    try:
        if text is None:
            print("[TTS] Got None, skipping speech.")
            return
        text = str(text)
        print(f"[TTS] Speaking: {text!r}")

        # Try pyttsx3 inside this thread
        try:
            import pyttsx3

            engine = pyttsx3.init()
            engine.setProperty("rate", 170)
            engine.setProperty("volume", 1.0)
            engine.say(text)
            engine.runAndWait()
            try:
                engine.stop()
            except Exception:
                pass
            return
        except Exception as e_py:
            print("[TTS] pyttsx3 failed:", e_py)
            traceback.print_exc()

        # Windows fallback via PowerShell
        if platform.system() == "Windows":
            try:
                ps_script = (
                    'Add-Type -AssemblyName System.speech;'
                    f'(New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak("{text.replace("'\', \'\\\"\')}")}')
                subprocess.run(["powershell", "-Command", ps_script], check=True)
                return
            except Exception as e_ps:
                print("[TTS] PowerShell fallback failed:", e_ps)
                traceback.print_exc()

        print("[TTS] No TTS available, printing instead.")
        print(text)

    except Exception as outer:
        print("[TTS] Unexpected error:", outer)
        traceback.print_exc()


def _listen_blocking():
    """Blocking speech recognition logic in a separate thread"""
    with sr.Microphone() as source:
        print("🎙️ Listening...")
        recognizer.adjust_for_ambient_noise(source)
        try:
            audio = recognizer.listen(source, timeout=5, phrase_time_limit=7)
            query = recognizer.recognize_google(audio)
            print(f"🗣️ You: {query}")
            return query
        except sr.WaitTimeoutError:
            print("⚠️ Timeout: No speech detected.")
            return None
        except sr.UnknownValueError:
            print("⚠️ Sorry Sir, I didn't catch that.")
            return None
        except sr.RequestError:
            print("⚠️ Speech recognition is unavailable right now.")
            return None


async def listen_to_user():
    """🎙️ Listen asynchronously and return recognized speech"""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(executor, _listen_blocking)


async def speak(text: str):
    """🔈 Speak text asynchronously with debug info."""
    if text is None:
        print("[TTS] speak() called with None")
        return
    if not isinstance(text, str):
        if hasattr(text, "content"):
            text = str(text.content)
        else:
            text = str(text)

    print(f"🤖 RUDRA (text): {text!r}")
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(executor, _speak_blocking, text)


@tool
def execute_action(action: str):
    """
    Executes a dynamic action:
    - URLs: open in browser
    - Apps: run via subprocess
    - Windows commands
    """
    try:
        if action.startswith("http://") or action.startswith("https://"):
            webbrowser.open(action)
            return f"🌐 Opening {action}"
        subprocess.Popen(action, shell=True)
        return f"⚙️ Executing: {action}"
    except Exception as e:
        return f"❌ Failed: {str(e)}"


search_tool = TavilySearchResults(max_results=1)
tools = [search_tool, execute_action]

llm_with_tool = llm.bind_tools(tools=tools)


class BasicChatbotState(TypedDict):
    messages: Annotated[list, add_messages]
    cot: Annotated[list, add_messages]
    tool_mes: Annotated[list, add_messages]


def chatbot(state):
    reply = llm_with_tool.invoke(state["messages"])
    state["messages"].append(reply)
    return {"messages": state["messages"]}


def tool_router(state: BasicChatbotState):
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and len(last_message.tool_calls) > 0:
        print("[DEBUG] Tool call detected.")
        return "tool_node"
    return END


tool_node = ToolNode(tools=tools)
graph = StateGraph(BasicChatbotState)

graph.add_node("chatbot", chatbot)
graph.add_node("tool_node", tool_node)

graph.set_entry_point("chatbot")
graph.add_conditional_edges("chatbot", tool_router)
graph.add_edge("tool_node", "chatbot")

app = graph.compile(checkpointer=memory)

print(app.get_graph().draw_mermaid())
app.get_graph().print_ascii()

config = {"configurable": {"thread_id": 1}}

print("🤖 RUDRA is online. Say 'exit' to quit.")


async def main():
    await speak("RUDRA is online, Sir. How may I assist you?")
    while True:
        user_input = await listen_to_user()
        if not user_input:
            continue
        if user_input.lower() in ["exit", "quit", "end"]:
            await speak("Goodbye, Sir. Shutting down now.")
            break

        print(f"[DEBUG] Processing: {user_input}")
        initial_messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_input),
        ]
        result = app.invoke({"messages": initial_messages}, config=config)

        bot_reply = result["messages"][-1].content
        print("REPLY TYPE:", type(bot_reply))
        print("REPLY REPR:", repr(bot_reply)[:500])

        print("[INFO] RUDRA Answer Received")
        await speak(bot_reply)
        print("[INFO] RUDRA Answer Spoken")


if __name__ == "__main__":
    asyncio.run(main())
