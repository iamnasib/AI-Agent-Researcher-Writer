from typing import TypedDict, List
from langgraph.graph import StateGraph, END,START
from langchain_community.tools.ddg_search import DuckDuckGoSearchRun
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

class AgentState(TypedDict):
    topic:str
    research_data:List[str]
    blog_post:str

def researcher(state:AgentState):
    search=DuckDuckGoSearchRun()
    try:
        res = search.run(f"Key facts and latest information about {state['topic']}")

    except Exception as e:
        res=f"Could not find Data {e}"

    return {"research_data":state.get("research_data",[]) + [res]}

prompt = ChatPromptTemplate.from_template(
    '''
    You are a Senior Blog Writer.
    Write a short, engaging blog post about "{topic}" using only this research:
    {data}

    return only the blog post.
    '''
)

def writer(state:AgentState):
    llm=ChatOllama(model='llama3.2',temperature=0.7)

    data = state['research_data'][-1] if state['research_data'] else ""

    res= (prompt|llm).invoke({"topic":state['topic'], "data":data})

    return {'blog_post': res.content}

workflow = StateGraph(AgentState)

workflow.add_node('Researcher', researcher)
workflow.add_node('Writer',writer)

workflow.add_edge(START,'Researcher')
workflow.add_edge("Researcher", 'Writer')
workflow.add_edge("Writer", END)

app = workflow.compile()

if __name__ == "__main__":

    user_input=input("Enter the topic for which you want to research and write a blog: ")

    inputs :AgentState={
        "topic":f"{user_input}",
        "research_data":[],
        "blog_post":""
    }

    result=app.invoke(inputs)

    with open("blog_post.txt","w") as f:
        f.write(result['blog_post']) 