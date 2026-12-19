from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from dotenv import load_dotenv

load_dotenv()

loader = PyPDFLoader("document_loaders/data/test.pdf")
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=10, chunk_overlap=1)
texts = splitter.split_documents(docs)
print(len(texts))