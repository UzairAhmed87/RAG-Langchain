from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
load_dotenv()

pdf_path = "document_loaders/data/test.pdf"

loader = PyPDFLoader(pdf_path)
docs = loader.load()
splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=10)
texts = splitter.split_documents(docs)
template = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that summarizes the text"),
    ("human", "{text}")
])

model = ChatGroq(model="openai/gpt-oss-20b", temperature=0)
prompt = template.format_messages(text=docs[0].page_content)
response = model.invoke(prompt)
print(response.content)