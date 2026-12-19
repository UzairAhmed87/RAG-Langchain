from langchain_community.document_loaders import TextLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_text_splitters import CharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()
splitter = CharacterTextSplitter(separator="", chunk_size=10, chunk_overlap=1)
loader = TextLoader("document_loaders/data/test.txt")
docs = loader.load()
texts = splitter.split_documents(docs)
print(texts)
model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
)

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that summarizes the text."),
    ("human", "{input}"),
])

prompt = prompt.format_messages(input=docs[0].page_content)

response = model.invoke(prompt)

print(response.content)