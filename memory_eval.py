"""How well does the memory step sort messages? Needs llama-server on 8081. Run: .venv/bin/python memory_eval.py"""
import time

from memory import route

URL = "http://127.0.0.1:8081/v1"
EX=[("save",x) for x in ["My dog is called Miso.","I'm vegetarian, just so you know.","My sister Priya lives in Pune.","I've started learning Japanese this month.","Remember that my flight is on Friday.","I prefer short answers.","I work on a voice agent project.","My favourite colour is teal.","Yeah so uh, I usually wake up at six."]]
EX+=[("forget",x) for x in ["Forget that my name is Sam.","Please delete what you know about my name.","Can you forget the thing about my dog?"]]
EX+=[("none",x) for x in ["Hello, how are you?","Tell me a joke.","What is seven times eight?","What's my name?","Why is the sky blue?","Thanks, that was helpful.","Can you say that again more slowly?","I'm just testing the microphone.","What did we talk about regarding my garden?","Do you remember the book I mentioned last month?","I want you to write me a JavaScript function.","I am not sure, what do you think?"]]
ok=0;t=time.time()
for want,s in EX:
    r=route(s,URL); good=r["action"]==want; ok+=good
    if not good or want!="none": print(("ok  " if good else "MISS"),want,"|",s,"->",r["action"],r["text"][:60])
print(f"SCORE {ok}/{len(EX)}  avg {(time.time()-t)/len(EX):.2f}s")
