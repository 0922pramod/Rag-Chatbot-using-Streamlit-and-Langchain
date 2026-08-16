import os
import logging
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"]="1"
os.environ["TOKENIZIERS_PARALLELISM"]="false"
from transformers import logging as tf_logging 
tf_logging.set_verbosity_error()
import nltk
import streamlit as st
from langchain_community.document_loaders import  DirectoryLoader, PyPDFLoader
from dotenv import load_dotenv
load_dotenv()
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import MessagesPlaceholder

from langchain_huggingface import HuggingFaceEmbeddings

# from langchain_community.vectorstores import Chroma

from langchain_groq import ChatGroq

from pdf2image import convert_from_path

# to connect llm to Rag pipeline
from langchain_classic.chains import create_retrieval_chain

from langchain_core.prompts import ChatPromptTemplate

from langchain_classic.chains.combine_documents import create_stuff_documents_chain

poppler_bin_path=r'C:\Users\Pramod B\Downloads\Release-26.02.0-0.zip\poppler-26.02.0\Library\bin'

#to read the text in image
import pytesseract
pytesseract.pytesseract.tesseract_cmd=r'C:\Program Files\Tesseract-OCR\tesseract.exe'



#load all the pdf
#loader=DirectoryLoader("docs_dir")
#documents=loader.load()



st.set_page_config(
  page_title="Chat bot",
  page_icon="🤖",
  layout="centered"
)

st.title(" 7th Grade Social Science AI Assistant")


# using huggingface embedding
#embeddings=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


#text_splitter into chunks

 
#vector db
@st.cache_resource(show_spinner="loading textbook knowledge base...")
def load_vectorstore():
  nltk.download("punkt_tab", quiet=True)
  embeddings=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
  persist_directory="./vector_db"
  if os.path.exists(persist_directory) and os.listdir(persist_directory):
    return Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings
    )
  else:
    print("creating new vector db")
    documents=[]
    docs_dir="./docs_dir"

# Check if docs_dir exists
    if not os.path.exists(docs_dir):
      print(f"Error: {docs_dir} directory does not exist!")
      exit(1)

    for file in os.listdir(docs_dir):
      if file.endswith(".pdf"):
        file_path=os.path.join(docs_dir, file)
        try:
            loader=PyPDFLoader(file_path)
            loaded_pages=loader.load()
            documents.extend(loaded_pages)
        except Exception as e:
            print(f"skipped {file} due to error: {e}")

# Check if documents were loaded
    if not documents:
      print("Error: No documents were loaded from docs_dir!")
      return None

    
    text_splitter=RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=500)
    docs=text_splitter.split_documents(documents)
    return Chroma.from_documents(
      documents=docs,
      embedding=embeddings,
      persist_directory=persist_directory
    )
vectorstore=load_vectorstore()



# persist_directory="./vector_db"
# if os.path.exists(persist_directory) and os.listdir(persist_directory):
#   vectorstore=Chroma(
#     persist_directory=persist_directory,
#     embedding_function=embeddings
#   )

  
# else:
#   print("creating new vector db")
#   vectorstore=Chroma.from_documents(
#     documents=docs,
#     embedding=embeddings,
#     persist_directory=persist_directory
  
#   )


# v-db to retriever
retriever=vectorstore.as_retriever(search_type="similarity", search_kwargs={"k":3})

llm=ChatGroq(
  model="llama-3.1-8b-instant",
  temperature=0.0
)

# rag prompt
prompt=ChatPromptTemplate.from_messages([
  ("system", "Answer the user's question using strictly the provided context :\n\n{context}"),
  MessagesPlaceholder(variable_name="chat_history"),
  ("user", "{input}")
])
#creating the retrieval chain

document_chain=create_stuff_documents_chain(llm, prompt)

rag_chain=create_retrieval_chain(retriever, document_chain)

if "chat_history" not in st.session_state:
  st.session_state.chat_history=[]

for message in st.session_state.chat_history:
  with st.chat_message(message["role"]):
    st.markdown(message["content"])

user_input=st.chat_input("Ask any anything about your documents...")

if user_input:
  st.chat_message("user").markdown(user_input)
  formatted_history=[]
  for msg in st.session_state.chat_history:
    role="human" if msg["role"] =="user" else "assistant"
    formatted_history.append((role, msg["content"]))
  

  with st.chat_message("assistant"):
    with st.spinner("Thinking..."):
      response=rag_chain.invoke({"input":user_input, "chat_history":formatted_history})
      answer=response["answer"]
      st.markdown(answer)
  st.session_state.chat_history.append({"role":"user", "content":user_input})
  
  st.session_state.chat_history.append({"role":"assistant", "content":answer})
  