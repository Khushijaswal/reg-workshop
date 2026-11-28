
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_classic.chains import RetrievalQA
from llm import create_llm

def process_pdf(file_path: str = "./resume.pdf"):
    loader = PyPDFLoader(file_path)
    document = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=150
    )
    chunks = splitter.split_documents(document)
    return chunks

embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_store = Chroma(
    embedding_function=embedding,
    collection_name="resume_data_collection",
    persist_directory="./vector_db"
)

def ingest_data():
    chunks = process_pdf()
    vector_store.add_documents(chunks)
    return "data ingestion completed"

def reg_chain(query: str):
    llm = create_llm()
    retriever = vector_store.as_retriever(
        search_kwargs={"k": 3}
    )
    chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever
    )
    return chain.invoke(query)

if __name__ == "__main__":
    print(ingest_data())
    query = input("enter your query: ")
    response = reg_chain(query)
    print(response)