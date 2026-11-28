from langchain_ollama import ChatOllama
from dotenv import load_dotenv
load_dotenv
def create_llm():
    llm = ChatOllama(
        model="qwen3:0.6b",
        temperature=0.3,
        num_predict=1024
        )
    return llm
if __name__=="__main__":
    llm = create_llm()
    res =llm.invoke("Hello!Introduce yourself in one line.")
    print(res.content)