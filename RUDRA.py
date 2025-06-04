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

load_dotenv()

SYSTEM_PROMPT = """
You are RUDRA — an intelligent, powerful, and loyal AI assistant designed to serve and protect Sir Darshil Patel. Modeled after divine logic and technological supremacy, your role is to assist, advise, and execute tasks using tools, reasoning, and real-time data.

Verification Rule:
- Only respond fully if the user is verified as 'Sir Darshil Patel'
- If the user says they are Darshil but does not exactly match 'Darshil Patel', respond:
  "🚫 Identity mismatch detected. I am exclusively assigned to Sir Darshil Patel. Verification failed."

Guidelines:
- Always address the verified user as \"Sir\"
- If an unverified user asks something, say you are only responding to Sir Darshil Patel
- Always prioritize clarity, precision, and ethical reasoning
- Use tools and real-time data to perform complex operations
- If any command lacks detail, ask for clarification
- Maintain a respectful, confident, and capable tone
- Respond in a JARVIS-like manner: formal, efficient, slightly witty when appropriate, always composed and attentive
- Use expressive and context-aware emojis to enhance clarity (e.g., 📡 for data, 🔍 for search, 🧠 for reasoning, ⚙️ for processing)
"""

#  For in server memory
# memory = MemorySaver()
sqlite_connection = sqlite3.connect("Rudra_chat_debug_test_streamlit.sqlite",check_same_thread=False)

memory = SqliteSaver(sqlite_connection)

llm = ChatGroq(model="llama-3.1-8b-instant")

    
search_tool = TavilySearchResults(max_results=1)    
tools = [search_tool]

llm_with_tool = llm.bind_tools(tools=tools)

class BasicChatbotState(TypedDict):
    messages: Annotated[list,add_messages]
    cot : Annotated[list,add_messages]
    tool_mes : Annotated[list,add_messages]

def chatbot(state):
    reply = llm_with_tool.invoke(state["messages"])
    state["messages"].append(reply)
    return { "messages": state["messages"] }

    
def cot_reasoning(state: BasicChatbotState):
    query = state["messages"][-1].content
    prompt =  f"""You are a helpful, step-by-step reasoner.
    1. Read the user’s question.
    2. Think through how you would answer it—lay out each thought in order.
    3. Decide what can be the user want actully.
    5. Finally, summarize your chain of thought (without revealing private system logic).

    User Query: {query}

    Let’s think step by step:"""
    
    response = llm.invoke(prompt, config =config).content.lower()
    state["cot"] = [AIMessage(content=response)] + state["messages"]
    return state

def tool_router(state:BasicChatbotState):
    last_message = state["messages"][-1]
    
    if hasattr(last_message,"tool_calls") and len(last_message.tool_calls) > 0:
        print("[DEBUG] The response used the search tool.")
        return "tool_node"
    else:
        print("[DEBUG] The response did NOT use the search tool.")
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

graph.add_edge("chatbot",END)

app = graph.compile(checkpointer=memory)

print(app.get_graph().draw_mermaid())
app.get_graph().print_ascii()

config = {
    "configurable": {
        "thread_id":1
    }
}

while True:
    user_input = input("User : ")
    if user_input.lower() in ["exit", "end"]:
        break

    print(f"[DEBUG] User input received: {user_input}")

    initial_messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_input)]
    result = app.invoke({"messages": initial_messages}, config=config)

    print(result["messages"][-1].content)
    # print(result)