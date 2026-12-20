from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()
embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
vector_store = Chroma(embedding_function=embeddings, persist_directory="chroma_db/OS")
retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 3, "fetch_k": 10, "lambda_mult": 0.5},
)
llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)
prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful assistant. 
    
    use ONLY the provided context to answer the question.

    If the answer is not present in the context,
    say: "I could not find the answer in the document"
    """),
    ("human", """Context: {context}
    Question: {question}""")
])
print("Welcome to the chatbot! Type 'exit' to end the conversation.")
while True:
    print("\n" + "="*100)
    question = input("Enter a question: ")
    if question == "exit":
        break
    docs = retriever.invoke(question)
    context = "\n".join([doc.page_content for doc in docs])
    final_prompt = prompt.invoke({"context": context, "question": question})
    response = llm.invoke(final_prompt)
    print(f"Answer: {response.content}")