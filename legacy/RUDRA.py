from typing import List , TypedDict , Annotated
from langgraph.graph import add_messages , StateGraph , END
from langchain_groq import ChatGroq
from langchain_core.messages import AIMessage ,  HumanMessage , SystemMessage
from langchain_community.tools.tavily_search import TavilySearchResults
from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3
from langgraph.prebuilt import ToolNode
from langchain.tools import tool
import asyncio

import sqlite3
import subprocess
import os
import webbrowser
import speech_recognition as sr
import pyttsx3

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

#  For in server memory
# memory = MemorySaver()
sqlite_connection = sqlite3.connect("Rudra_chat_debug_test_streamlit.sqlite",check_same_thread=False)

memory = SqliteSaver(sqlite_connection)

llm = ChatGroq(model="llama-3.1-8b-instant")

engine = pyttsx3.init()
engine.setProperty("rate", 170)
engine.setProperty("volume", 1.0)
recognizer = sr.Recognizer()

def _speak_blocking(text: str):
    """Blocking pyttsx3 speech execution."""
    engine.say(text)
    engine.runAndWait()

async def listen_to_user():
    """🎙️ Listen asynchronously and return recognized speech"""
    with sr.Microphone() as source:
        print("🎙️ Listening...")
        recognizer.adjust_for_ambient_noise(source)
        audio = recognizer.listen(source)

    try:
        query = recognizer.recognize_google(audio)
        print(f"🗣️ You: {query}")
        return query
    except sr.UnknownValueError:
        await speak("⚠️ Sorry Sir, I didn't catch that.")
        return None
    except sr.RequestError:
        await speak("⚠️ Speech recognition is unavailable right now.")
        return None
    

async def speak(text: str):
    """🔈 Speak text asynchronously"""
    print(f"🤖 RUDRA: {text}")
    engine.say(text)
    engine.runAndWait()
    await asyncio.sleep(0.3)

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
tools = [search_tool , execute_action]

llm_with_tool = llm.bind_tools(tools=tools)

class BasicChatbotState(TypedDict):
    messages: Annotated[list,add_messages]
    cot : Annotated[list,add_messages]
    tool_mes : Annotated[list,add_messages]

def chatbot(state):
    reply = llm_with_tool.invoke(state["messages"])
    state["messages"].append(reply)
    return { "messages": state["messages"] }

    
# def cot_reasoning(state: BasicChatbotState):
#     query = state["messages"][-1].content
#     prompt =  f"""You are a helpful, step-by-step reasoner.
#     1. Read the user’s question.
#     2. Think through how you would answer it—lay out each thought in order.
#     3. Decide what can be the user want actully.
#     5. Finally, summarize your chain of thought (without revealing private system logic).

#     User Query: {query}

#     Let’s think step by step:"""
    
#     response = llm.invoke(prompt, config =config).content.lower()
#     state["cot"] = [AIMessage(content=response)] + state["messages"]
#     return state

def tool_router(state:BasicChatbotState):
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and len(last_message.tool_calls) > 0:
        print("[DEBUG] Tool call detected.")
        return "tool_node"
    return END
    
tool_node = ToolNode(tools=tools)    
graph = StateGraph(BasicChatbotState)

graph.add_node("chatbot",chatbot)
graph.add_node("tool_node",tool_node)
# graph.add_node("cot_node",cot_reasoning)

graph.set_entry_point("chatbot")

# graph.add_edge("cot_node","chatbot")
graph.add_conditional_edges("chatbot",tool_router)
# graph.add_edge("chatbot","tool_node")
graph.add_edge("tool_node","chatbot")

# graph.add_edge("chatbot",END)

app = graph.compile(checkpointer=memory)

print(app.get_graph().draw_mermaid())
app.get_graph().print_ascii()

config = {
    "configurable": {
        "thread_id":1
    }
}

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
        initial_messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_input)]
        result = app.invoke({"messages": initial_messages}, config=config)
        bot_reply = result["messages"][-1].content
        print("[INFO] RUDRA Ans Recieved")
        await speak(bot_reply)
        print("[INFO] RUDRA Ans Spoken")

if __name__ == "__main__":
    asyncio.run(main())