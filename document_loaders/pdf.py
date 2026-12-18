from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

loader = PyPDFLoader("document_loaders/data/test.pdf")
docs = loader.load()

print(docs)

model = ChatGroq(model="openai/gpt-oss-20b", temperature=0)

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that summarizes the text."),
    ("human", "{input}"),
])

prompt = prompt.format_messages(input=docs[0].page_content)

response = model.invoke(prompt)

print(response.content)