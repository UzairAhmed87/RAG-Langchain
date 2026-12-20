from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_classic.retrievers import MultiQueryRetriever
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()
docs = [
    Document(page_content="Hello, how are you?", metadata={"source": "source1"}),
    Document(page_content="I am fine, thank you!", metadata={"source": "source2"}),
    Document(page_content="What is your name?", metadata={"source": "source3"}),
    Document(page_content="My name is John Doe", metadata={"source": "source4"}),
    Document(page_content="What is the weather like today?", metadata={"source": "source5"}),
    Document(page_content="The weather is sunny", metadata={"source": "source6"}),
    Document(page_content="What is the weather like tomorrow?", metadata={"source": "source7"}),
    Document(page_content="The weather is cloudy", metadata={"source": "source8"}),
]
embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
vector_store = Chroma.from_documents(documents=docs, embedding=embeddings, persist_directory="chroma_db/multiquery")
retriever = vector_store.as_retriever()
llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)
retriever = MultiQueryRetriever.from_llm(llm=llm, retriever=retriever)

docs = retriever.invoke("What is the main topic of the document?")
print(docs)