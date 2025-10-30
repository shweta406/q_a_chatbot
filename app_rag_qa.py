import streamlit as st
import os
from langchain_groq import ChatGroq
from langchain_community.embeddings import OllamaEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFDirectoryLoader

from dotenv import load_dotenv
load_dotenv()
## load the groq api key
#os.environ['OPENAI_API_KEY']=os.getenv("OPENAI_API_KEY")
os.environ['GROQ_API_KEY']=os.getenv("GROQ_API_KEY")
groq_api_key=os.getenv("GROQ_API_KEY")
llm=ChatGroq(groq_api_key=groq_api_key,model_name="Llama3-8b-8192")

prompt=ChatPromptTemplate.from_template(
    """
    Answer the questions based on the provided context only.
    please provide the most accurate response based on the question.
    <context>
    {context}
    <context>
    Question:{input}
    
    
    """
)

def create_vector_embedding():
    if "vectors" not in st.session_state:  #hm session state yani session id types bna rhe jisse vo yad rkhe ki..session state basically helps to remember vector store db.. basically memory create krne ke liye kr rhe
        #st.session_state.embeddings=OpenAIEmbeddings()
        st.session_state.embeddings=OllamaEmbeddings() #basically vectors is variable which is variable of session state
        #creating another session state variable
        st.session_state.loader=PyPDFDirectoryLoader("research_papers") ##data ingestion step
        st.session_state.docs=st.session_state.loader.load() ##complete document loading
        st.session_state.text_splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200) 
        st.session_state.final_documents=st.session_state.text_splitter.split_documents(st.session_state.docs[:50]) #final document ye save ho rha 
        #jyada time na le ye isliye khali top 50 documents diya
        st.session_state.vectors= FAISS.from_documents(st.session_state.final_documents,st.session_state.embeddings)
        #converting ur final documents INTO VECTORS than u are trying to store into vector database nd this vectors is ur vector database

st.title("RAG Document Q&A With Groq And Lama3")
user_prompt=st.text_input("enter your query from research paper")

if st.button("document embedding"): #agar ye button press kiya toh upar vla embedding wla func call hoga
    create_vector_embedding()
    st.write("vector database is ready")

import time

if user_prompt:
    document_chain=create_stuff_documents_chain(llm,prompt) #create a chain for passing a list of documents to model....jaise hi ye dogi prompt me jo context h uske andar ye sare list of documents chla jyege
    retriever=st.session_state.vectors.as_retriever() #creating retriever which act as interface to pass query to vector database in short
    retrieval_chain=create_retrieval_chain(retriever,document_chain)

    start=time.process_time()
    response=retrieval_chain.invoke({'input':user_prompt})
    print(f"response time:{time.process_time()-start}")

    st.write(response['answer'])

    ## with a streamlit expaander
    with st.expander("Document similarity search"):
        for i,doc in enumerate(response['context']):
            st.write(doc.page_content)
            st.write('----------------')


#ollama embeddings bhtt jyada time legi btt vo free h isliye hm vo use kr rhe jb paise aa jaye toh openai embeddings use kr lena vo fast hogi
#gpu jyada chahiye isliye run ni ho rha