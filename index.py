from langchain_google_genai import GoogleGenerativeAI
import os
from langchain.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser,StrOutputParser
from pydantic import BaseModel,Field
from typing import Literal
#import load_dotenv
#load_dotenv()
llm = GoogleGenerativeAI(model="gemini-3-flash-preview", google_api_key="AIzaSyBPLsptf4y1BND754--NG1gnBLYz_LTRLI")
stroutu=StrOutputParser()
prompt=PromptTemplate(
    template="""
you are a carrier expert,
given the job role :{job_role},
list out some 5 to 6 required skills for this job role in bullet points

""",
input_variables=["job_role"]
)
prompt_interviewquestions=PromptTemplate(
    template="""
based on the skills :{skills}
list out some 5 to 6 interview questions for this 
job role in a ordered list format
""",
input_variables=["skills"]
)
#it is a sequential chin the output of the 
# first prompt will be the input for the 
# second prompt and then the output of the
#  second prompt will be the final output it is an 
# example of sequential chain
chain_skills=prompt | llm | stroutu
chain_questions=prompt_interviewquestions | llm | stroutu

#result =chain_skills.invoke({"skills": "python,fe,devops,testing"})
final_chain =chain_skills | chain_questions
res=final_chain.invoke({
"job_role":"python full stack dev"
})
print(res)

final_chain.get_graph().print_ascii()
#res=chain_skills.invoke({"job_role": "data scientist"})
#print(result) 
#strout=StrOutputParser()