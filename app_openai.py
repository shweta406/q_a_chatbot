# paid h toh bs smj lo jb ameer admi bn jana tb run krana

import streamlit as st
import openai
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

import os
from dotenv import load_dotenv

load_dotenv()


## langsmith tracking
os.environ['LANGCHAIN_API_KEY']=os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"]="true"
os.environ["LANGCHAIN_PROJECT"]="Q&A CHATBOT WITH OPENAI"


## prompt template
prompt=ChatPromptTemplate.from_messages(
    [
        ("system","you are a helpful assistant. please response to the user queries"),
        ("user","Question:{question}")
    ]
)


#temperature ki value 0 to 1 ke beech me hoti if near to 0 toh jyada creative ni hota same ans deta lagbhag same ques ke liye btt agr near to 1 toh diff ans to same ques
def generate_response(question,api_key,llm,temperature,max_tokenx):
    openai.api_key=api_key
    llm=ChatOpenAI(model=llm)
    output_parser=StrOutputParser()
    chain=prompt|llm|output_parser
    answer=chain.invoke({"question":question}) #key name should be same
    return answer


#title of the app
st.title("enhanced q&a chatbot with openai")

# sidebar for settings
st.sidebar.title("settings")
api_key=st.sidebar.text_input("enter your open ai api key:",type="password")

#drop down to select various open ai models
llm=st.sidebar.selectbox("select an open ai model",["gpt-4o","gpt-4-turbo","gpt-4"])

#adjust response parameter
temperature=st.sidebar.slider("Temperature",min_value=0.0,max_value=1.0,value=0.7) #0.7 is default value
max_tokens = st.sidebar.slider("Max Tokens",min_value=50,max_value=300, value=150)

#main interface for user input
st.write("go ahead and ask any question")
user_input=st.text_input("You:")

if user_input:
    response=generate_response(user_input,api_key,llm,temperature,max_tokens)
    st.write(response)
else:
    st.write("please provide the query")
