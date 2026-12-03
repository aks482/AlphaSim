"""The research assistant: Claude, run through the Claude Agent SDK, with the simulator as its tools.

    tools.py     what it can do with the simulator; plain functions, usable without the SDK
    memory.py    its journal, learnings and experiment log, which carry research from one chat to the next
    context.py   what it's told at the start of every chat
    server.py    exposes the tools to the SDK
    session.py   one chat: the SDK client, the events sent to the browser, and permission prompts

The SDK is an optional dependency (pip install -e ".[assistant]"), imported only by server.py and session.py.
"""
