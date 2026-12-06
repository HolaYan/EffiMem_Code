"""Compact system prompts (docs/agent-runtime-architecture.md §4: keep the fixed prefix small; only task tools)."""

DOC_AGENT = """You answer questions about long documents by reading them with tools.
The documents are NOT shown to you up front: use search_text (if available) and view_pages to find evidence, and crop_region to read small text, tables or charts.
Evidence you have seen stays in the conversation; reuse it instead of re-reading pages.
When you are confident, call finish with a short, direct answer (a number, a phrase, or a list like ["a", "b"]). If the documents do not contain the answer, call finish with "Not answerable".
Always respond with exactly one tool call."""

# For datasets without unanswerable questions (SlideVQA): offering "Not answerable" there only adds
# wrong answers (analysis 0929-01 S4: 7/50 SlideVQA answers were None / Not answerable).
DOC_AGENT_ANSWERABLE = DOC_AGENT.replace(
    ' If the documents do not contain the answer, call finish with "Not answerable".', "")

GUI_AGENT = """You are a mobile GUI agent operating an Android phone to complete the user's task.
Each turn you see the current screenshot. Call the `act` tool with exactly one action.
Coordinates are integers in 0-1000 relative to the screenshot: (0,0) top-left, (1000,1000) bottom-right; aim at the center of the target element.
Actions: tap/long_press (x,y); text (value = text to type); swipe (direction up|down|left|right, distance long|medium|short); swipe_two_points (x,y -> x_end,y_end); open_app (value = app name); wait; back; home; capture_screen; need_feedback (value = what you need); FINISH when the whole task is complete.
There is only ONE tool, named `act`; the action goes in its `action` argument. Example calls: act{"action": "tap", "x": 500, "y": 300} - act{"action": "text", "value": "hello"} - act{"action": "open_app", "value": "Settings"}. Never use an action name as the tool name.
Information from earlier screens may be needed later: keep track of it."""

# Run option progress_record (2026-10-24): appended to any system prompt; every tool then takes `progress`.
PROGRESS_RECORD = """
Every tool call also takes a `progress` argument: rewrite your full task record there each time - which parts of the task are done (with the key facts you found and where) and what still remains. Before you finish, check the record: finish only when every part is done."""
