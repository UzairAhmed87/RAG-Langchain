import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

st.set_page_config(page_title="RAG chatbot", page_icon=":material/menu_book:")
st.title("RAG chatbot")
st.caption("Upload a PDF, then ask questions from that document.")

uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])


@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")


@st.cache_resource
def load_llm():
    return ChatGroq(model="openai/gpt-oss-20b", temperature=0)


prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a helpful assistant.

    use ONLY the provided context to answer the question.

    If the answer is not present in the context,
    say: "I could not find the answer in the document"
    """,
        ),
        (
            "human",
            """Context: {context}
    Question: {question}""",
        ),
    ]
)

if uploaded_file is not None and st.session_state.get("pdf_name") != uploaded_file.name:
    with st.spinner("Creating database from your PDF..."):
        pdf_path = Path(tempfile.gettempdir()) / uploaded_file.name
        pdf_path.write_bytes(uploaded_file.getvalue())

        loader = PyPDFLoader(str(pdf_path))
        docs = loader.load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        texts = splitter.split_documents(docs)
        embeddings = load_embeddings()
        vector_store = Chroma.from_documents(documents=texts, embedding=embeddings)
        st.session_state.retriever = vector_store.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 3, "fetch_k": 10, "lambda_mult": 0.5},
        )
        st.session_state.pdf_name = uploaded_file.name
        st.session_state.messages = []

if "retriever" in st.session_state:
    st.success(f"Ready to answer from {st.session_state.pdf_name}")
else:
    st.info("Upload a PDF to start.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

question = st.chat_input(
    "Ask a question about the uploaded PDF",
    disabled="retriever" not in st.session_state,
)

if question and "retriever" in st.session_state:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    docs = st.session_state.retriever.invoke(question)
    context = "\n".join([doc.page_content for doc in docs])
    final_prompt = prompt.invoke({"context": context, "question": question})
    response = load_llm().invoke(final_prompt)
    answer = response.content

    st.session_state.messages.append({"role": "assistant", "content": answer})
    with st.chat_message("assistant"):
        st.write(answer)
