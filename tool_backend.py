from langchain.schema import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.prompts import PromptTemplate,ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import AIMessage,HumanMessage,BaseMessage,ToolMessage
# from langchain_core.runnables import RunnableLambda,RunnableParallel,RunnablePassthrough
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_community.utilities import OpenWeatherMapAPIWrapper



import os
load_dotenv()
travly=os.getenv('tavily_api')
weather=os.getenv('openweathermap_api')
os.environ["OPENWEATHERMAP_API_KEY"] = weather
os.environ["TAVILY_API_KEY"] = travly 

from typing import TypedDict,Annotated,List
from langgraph.graph import StateGraph,END,START
from langchain.tools import tool
from langgraph.prebuilt import ToolNode,tools_condition
from langgraph.graph.message import add_messages
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3

db=sqlite3.connect(database='chatbot.db',check_same_thread=False)
checkpointer=SqliteSaver(conn=db)

api_key=os.getenv('chatgrok_api')
llm=ChatGroq(model="llama-3.1-8b-instant",api_key=api_key)

embedings= HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

db = FAISS.load_local('my_faiss_index', embedings, allow_dangerous_deserialization=True)

retriever = db.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 2, "lambda_mult": 0.5}
)

from langchain_tavily import TavilySearch

from langchain.tools.retriever import create_retriever_tool
@tool
def calculator(first_num: float, second_num: float, operation: str) -> dict:
    """
    Perform a basic arithmetic operation on two numbers.
    Supported operations: add, sub, mul, div
    """
    try:
        if operation == "add":
            result = first_num + second_num
        elif operation == "sub":
            result = first_num - second_num
        elif operation == "mul":
            result = first_num * second_num
        elif operation == "div":
            if second_num == 0:
                return {"error": "Division by zero is not allowed"}
            result = first_num / second_num
        else:
            return {"error": f"Unsupported operation '{operation}'"}
        
        return {"first_num": first_num, "second_num": second_num, "operation": operation, "result": result}
    except Exception as e:
        return {"error": str(e)}
    
system_prompt = """You are an AI assistant.

Guidelines:
- If the user asks a **medical question** (symptoms, diseases, treatments, medicines, diagnosis, etc.), you MUST use the `medical_rag_tool` to find the answer.
- If the medical_rag_tool does not provide a relevant answer, reply only with: "Sorry, I don’t know." Do NOT try to guess or give your own medical advice.
- If the user asks about **current or recent events**, always use the `search_tool`.
- For all other questions, respond normally without using any tool.
- Never provide medical advice directly without consulting the `medical_rag_tool`.
- Keep responses clear, concise, and helpful.
"""


medical_rag_tool = create_retriever_tool(
    retriever,
    name="medical_rag_tool",
    description=(
        "Use this tool to answer questions about medical conditions, "
        "symptoms, treatments, medications, and general health topics. "
        "It retrieves information from the medical knowledge base."
    ),
)

# search_tool = TavilySearchResults(max_results=2)
search_tool = TavilySearch(max_result=4)
tools = [search_tool,calculator,medical_rag_tool]

llm_with_tools = llm.bind_tools(tools)

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def chat_node(state: ChatState):
    """LLM node that may answer or request a tool call. """
    messages = state["messages"]
    messages= [HumanMessage(content=system_prompt)] + messages
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

tool_node=ToolNode(tools)

graph=StateGraph(ChatState)
graph.add_node('chat_node',chat_node)
graph.add_node('tools',tool_node)

graph.add_edge(START,'chat_node')
graph.add_conditional_edges('chat_node',tools_condition)
graph.add_edge('tools','chat_node')
chatbot=graph.compile(checkpointer=checkpointer)

def get_all_thread():

    all_thread=set()

    for checpoint in checkpointer.list(None):
        all_thread.add(checpoint.config['configurable']['thread_id'])
    return list(all_thread)
