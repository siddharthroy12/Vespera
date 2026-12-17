"""How often does the model pick the right memory tool? Needs llama-server running. Run: .venv/bin/python tool_eval.py"""
import asyncio, json, os, tempfile, urllib.request
os.environ["VESPERA_DATA"] = tempfile.mkdtemp()  # never touch real memories

from pipecat.adapters.services.open_ai_adapter import OpenAILLMAdapter
from pipecat.processors.aggregators.llm_context import LLMContext
import memory

memory.add("fact", "The user's name is Sam.")
CASES = [  # (what the user says, tool expected or None)
    ("My dog is called Miso.", "remember"), ("I'm vegetarian, just so you know.", "remember"),
    ("My sister Priya lives in Pune.", "remember"), ("I've started learning Japanese this month.", "remember"),
    ("Remember that my flight is on Friday.", "remember"), ("I prefer short answers.", "remember"),
    ("I work on a voice agent project.", "remember"), ("My favourite colour is teal.", "remember"),
    ("What did we talk about regarding my garden?", "recall"), ("Do you remember the book I mentioned last month?", "recall"),
    ("Forget that my name is Sam.", "forget"), ("Please delete what you know about my name.", "forget"),
    ("Hello, how are you?", None), ("Tell me a joke.", None), ("What is seven times eight?", None),
    ("What's my name?", None), ("Why is the sky blue?", None), ("Thanks, that was helpful.", None),
    ("Can you say that again more slowly?", None), ("I'm just testing the microphone.", None),
]
from bot_prompt import SYSTEM
system = SYSTEM + "\n\n" + memory.prompt_block()
tools = asyncio.run(OpenAILLMAdapter().get_llm_invocation_params(
    LLMContext([], tools=memory.TOOLS), system_instruction=None, convert_developer_to_user=True))["tools"]
right = 0
for said, want in CASES:
    body = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": said}],
            "tools": list(tools), "max_tokens": 200, "temperature": 0.3}
    req = urllib.request.Request("http://127.0.0.1:8081/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    msg = json.load(urllib.request.urlopen(req, timeout=60))["choices"][0]["message"]
    got = [c["function"]["name"] for c in msg.get("tool_calls") or []]
    ok = got == ([want] if want else [])
    right += ok
    if not ok:
        print(f"MISS  want={want} got={got or None} | {said} -> {(msg.get('content') or '')[:80]}")
print(f"{right}/{len(CASES)} correct")
