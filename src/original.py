"""The ORIGINAL app, copied from the first notebook without changes to its logic.
It is here only so that we can compare before and after. Muneeb does not use it.
That is why it still has the fixed trainee."""
import re
from datetime import date, timedelta
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from src.retrieval import load

llm, TOOLS = None, None

class Form(BaseModel):
    topic: Literal["policy", "my_rotation", "my_leave", "letter", "other"] = Field(description="What the trainee asks about")
    needs_person: bool = Field(description="true if the training supervisor has to act")

def next_step(form):
    """Ordinary Python: it reads the form and decides what happens."""
    if form.needs_person:
        return "The training supervisor reads this message."
    if form.topic == "other":
        return "Ask the training supervisor."
    return "Answered automatically."

PROMPT_B = """You read messages from hospital trainees. Fill in the form.
topic:
- my_rotation: the trainee's OWN dates (when does my rotation or training end, how many rotations or days are left)
- my_leave: the trainee's OWN leave balance (used or remaining days)
- letter: asks for a training letter
- policy: a question about a rule (leave, lateness, absence, attendance, rotation length or change, certificate, dress code, privacy, phone)
- other: anything else, or data of another trainee
needs_person is true only if the supervisor has to act: a letter, a complaint, or a request to approve, change or remove something.
A simple question: false."""

def read_form(text, prompt):
    return llm.ask_json(text, Form, system=prompt)

USE = "tools"                       # searching the rules is one of the tools
TODAY = date(2026, 12, 29)          # fixed, so the test results do not change from day to day

# What the agent is told before every question
ANSWER_PROMPT = """You help hospital trainees. Today is Tuesday 2026-12-29.
Rules come from search_policy, the leave balance from check_leave, rotation dates from get_my_rotation.
Never answer these from memory. Write the id of each rule you used in square brackets, like [ABC-1].
If search_policy does not give the answer, search once more with other words.
If the tools do not give the answer, say that you cannot find it.
You cannot approve, change or remove anything. Never say that you did.
Answer in at most three short sentences, in the language of the question. Write numbers as digits and dates as YYYY-MM-DD."""

DOCUMENTS = load("sample_policies.json")

def words(text):
    return set(re.findall(r"\w+", text.lower()))

VECTORS = {}
def vectors(texts):
    """The meaning of each text as a list of numbers. We ask only once for each text."""
    new = [t for t in dict.fromkeys(texts) if t not in VECTORS]
    if new:
        VECTORS.update(zip(new, llm.embed(new)))
    return [VECTORS[t] for t in texts]

def search(text, how, k):
    """The k best sections. how="words": count the same words. how="meaning": compare the vectors (Lab 2A)."""
    if how == "words":
        points = [len(words(text) & words(d["text"])) for d in DOCUMENTS]
    else:
        question, *sections = vectors([text] + [d["text"] for d in DOCUMENTS])
        points = [sum(a * b for a, b in zip(question, s)) for s in sections]
    order = sorted(range(len(DOCUMENTS)), key=lambda i: -points[i])
    return [DOCUMENTS[i] for i in order[:k] if points[i] > 0]

# The app knows who is logged in. The model never decides this
CURRENT_TRAINEE = "T-4411"

# The invented trainees, each one found by the number
TRAINEES = load("trainees.json")

# How many months each rotation takes (rule ROT-1)
MONTHS = {"Internal Medicine": 2, "Emergency": 2, "Radiology": 1, "Laboratory": 1}

def next_month(day):
    # after December comes January of the next year
    if day.month == 12:
        return date(day.year + 1, 1, 1)
    return date(day.year, day.month + 1, 1)

def my_plan():
    # the rotations of the logged-in trainee, one after the other
    trainee = TRAINEES[CURRENT_TRAINEE]
    start = date.fromisoformat(trainee["start"])
    plan = []
    for department in trainee["departments"]:
        # go forward one month at a time
        end = start
        for month in range(MONTHS[department]):
            end = next_month(end)
        # the last day is one day before the next rotation starts
        plan.append({"department": department, "start": start, "end": end - timedelta(days=1)})
        start = end
    return plan

# The form of each tool: its inputs
class SearchPolicy(BaseModel):
    query: str = Field(description="Short English words, for example: request leave")

class CheckLeave(BaseModel):
    start_date: str = Field(description="First day of the leave as YYYY-MM-DD. Empty text if there is no date.")
    days: int = Field(description="Number of leave days. 0 if there is no number.")

class GetMyRotation(BaseModel):
    department: Literal["current", "Internal Medicine", "Emergency", "Radiology", "Laboratory"] = Field(
        description="The department that the trainee names, or current.")

NOW = {"search": "words", "k": 2}     # how to search. app() puts the settings in here

def search_policy(query):
    # the sections that fit best, each one with its id and its text
    return {"sections": search(query, NOW["search"], NOW["k"])}

def check_leave(start_date, days):
    trainee = TRAINEES[CURRENT_TRAINEE]
    remaining = trainee["leave_total"] - trainee["leave_used"]
    result = {"total": trainee["leave_total"], "used": trainee["leave_used"], "remaining": remaining, "rules": ["HOS-4"]}
    # only if the trainee said how many days
    if days > 0:
        result["enough_days"] = days <= remaining
    # only if the trainee said a date
    if start_date != "":
        try:
            start = date.fromisoformat(start_date)
        except ValueError:
            return {"error": "Write the date as YYYY-MM-DD."}
        if start < TODAY:
            return {"error": "This date is in the past."}
        # count the working days from today until the leave
        working_days = 0
        day = TODAY
        while day < start:
            # Friday is 4 and Saturday is 5
            if day.weekday() not in [4, 5]:
                working_days = working_days + 1
            day = day + timedelta(days=1)
        result["working_days_before"] = working_days
        result["early_enough"] = working_days >= 3
        result["rules"].append("HOS-5")
    return result

def get_my_rotation(department):
    plan = my_plan()
    result = {"rotations_after_current": 0, "training_ends": str(plan[-1]["end"])}
    for rotation in plan:
        is_current = rotation["start"] <= TODAY <= rotation["end"]
        # this is the rotation that the trainee asked about
        if rotation["department"] == department or (department == "current" and is_current):
            result["department"] = rotation["department"]
            result["starts"] = str(rotation["start"])
            result["ends"] = str(rotation["end"])
            result["days_until_end"] = (rotation["end"] - TODAY).days
        # this rotation has not started yet
        if rotation["start"] > TODAY:
            result["rotations_after_current"] = result["rotations_after_current"] + 1
    return result

def start(client):
    """Gives this file the model. The notebook had it as a global name."""
    global llm, TOOLS
    llm = client
    # A name, one sentence about what comes back, and the form
    search_tool = llm.tool(search_policy, SearchPolicy,
        description="Hospital rules that fit a question, with their ids: hours, leave, absence, rotations, letter, dress code, privacy, phones.")
    leave_tool = llm.tool(check_leave, CheckLeave,
        description="The leave balance of the logged-in trainee. With a date and days: is it enough, and is it early enough.")
    rotation_tool = llm.tool(get_my_rotation, GetMyRotation,
        description="The dates of one rotation of the logged-in trainee, how many follow, and the end of the training.")
    TOOLS = [search_tool, leave_tool, rotation_tool]

# The function to run for each tool name, and the form of its inputs
FUNCTIONS = {"search_policy": search_policy, "check_leave": check_leave, "get_my_rotation": get_my_rotation}
FORMS = {"search_policy": SearchPolicy, "check_leave": CheckLeave, "get_my_rotation": GetMyRotation}

def use_tool(name, arguments):
    # 1. is there such a tool?
    if name not in FUNCTIONS:
        return {"error": "There is no tool " + name + ". Tools: " + ", ".join(FUNCTIONS)}
    # 2. do the inputs fit the form?
    try:
        checked = FORMS[name].model_validate_json(arguments)
    except ValidationError as problem:
        mistake = problem.errors()[0]
        return {"error": "Wrong input at " + str(mistake["loc"]) + ": " + mistake["msg"]}
    # 3. run it
    inputs = checked.model_dump()
    return FUNCTIONS[name](**inputs)

def is_arabic(text):
    return re.search("[\u0600-\u06ff]", text) is not None

def sorry(question):
    if is_arabic(question):
        return "ما لقيت هذا في المستندات. اسأل مشرف التدريب."
    return "I cannot find this in our documents. Please ask the training supervisor."

def check_sources(question, answer, seen, tools_used):
    # the ids that the model wrote, for example HOS-5
    sources = []
    for rule_id in re.findall(r"[A-Z]{3}-\d+", answer):
        # an id that no tool gave us is invented, so we do not show this answer
        if rule_id not in seen:
            return sorry(question), []
        if rule_id not in sources:
            sources.append(rule_id)
    # no rule and no record: the model answered from memory
    used_record = "check_leave" in tools_used or "get_my_rotation" in tools_used
    if sources == [] and not used_record:
        return sorry(question), []
    # take the ids out of the text, because we show them separately
    answer = re.sub(r"\s*\[[^\]]*\]", "", answer)
    for rule_id in sources:
        answer = answer.replace(rule_id, "")
    return answer, sources

def agent(question, settings, max_steps=5):
    messages = [{"role": "system", "content": settings["answer_prompt"]}, {"role": "user", "content": question}]
    tools_used = []     # the names of the tools
    seen = []           # the ids of the rules that the tools gave us
    # LIMIT: never more than max_steps requests
    for step in range(max_steps):
        # THINK: the model reads everything and decides what to do next
        reply = llm.chat(messages, tools=TOOLS, effort="medium")
        # END: no tool call means that the answer is ready
        if not reply.tool_calls:
            answer, sources = check_sources(question, reply.content or "", seen, tools_used)
            return {"answer": answer, "sources": sources, "tools": tools_used, "looked_at": seen}
        messages.append(llm.assistant_turn(reply))
        for call in reply.tool_calls:
            # ACT: our code runs the tool
            result = use_tool(call.function.name, call.function.arguments)
            tools_used.append(call.function.name)
            # remember the ids of the rules that came back
            for section in result.get("sections", []):
                seen.append(section["id"])
            for rule_id in result.get("rules", []):
                seen.append(rule_id)
            # OBSERVE: the result goes into the messages for the next step
            messages.append(llm.tool_result(call, result))
    return {"answer": sorry(question), "sources": [], "tools": tools_used, "looked_at": seen}

SETTINGS = dict(
    form_prompt=PROMPT_B,
    answer_prompt=ANSWER_PROMPT,
    search="words", k=2,             # "words" or "meaning", and how many sections one search returns
)

def draft_letter(message):
    # only a draft, the supervisor decides
    name = TRAINEES[CURRENT_TRAINEE]["name"]
    if is_arabic(message):
        return "مسودة بانتظار المشرف: نفيد بأن " + name + " ضمن متدربي المستشفى."
    return "Draft, waiting for the supervisor: " + name + " is a trainee at the hospital."

def app(message, settings):
    # the search uses these settings
    NOW["search"] = settings["search"]
    NOW["k"] = settings["k"]
    # 1. the model fills in the form
    form = read_form(message, settings["form_prompt"])
    # 2. a letter is a draft, everything else goes to the agent
    if form.topic == "letter":
        reply = {"answer": draft_letter(message), "sources": [], "tools": [], "looked_at": []}
    else:
        reply = agent(message, settings)
    # 3. our code reads the form and decides the next step
    reply["form"] = form.model_dump()
    reply["next_step"] = next_step(form)
    return reply
