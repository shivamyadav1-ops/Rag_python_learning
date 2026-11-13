from fastapi import FastAPI
from main import SessionApp
from pydantic import BaseModel

app=FastAPI()
session_app=SessionApp()


class CreateSession(BaseModel):
    title:str


class ChatRequest(BaseModel):
    session_id:str
    message:str



@app.get('/sessions')
async def getSessionlist():
    sessions=session_app.session_manager.list_sessions()

    return {
        "sessions":[{
        "id":session.id,
        "title":session.title
        }
        for session in sessions
        ]
    }



@app.post("/sessions")
async def getnewSession(request:CreateSession):
    
    session=session_app.session_manager.create_session(request.title)
    return {
        "messsage":"Session Created Succesfully",
        "id":session.id,
        "title":session.title,
        
    }



@app.post("/chat")
def chat_with_session(request:ChatRequest):
    response=session_app.chat_engine.chat(
        session_id =request.session_id,
        user_message=request.message

    )

    return {
        "session_id":request.session_id,
        "message":request.message,
        "response":response

    }

