"""Login, and the three tools. The app decides who the trainee is, never the model."""
import re
from datetime import date, timedelta
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.retrieval import load, search

TODAY = date(2026, 12, 29)          # fixed, so the test results do not change from day to day
TRAINEES = load("trainees.json")

# How many months each rotation takes (rule ROT-1)
MONTHS = {"Internal Medicine": 2, "Emergency": 2, "Radiology": 1, "Laboratory": 1}

# ---------------------------------------------------------------- login and session
def login(trainee_id):
    """Authentication: who is this? Returns a new session, or None if we do not know the id.
    A demo only: there is no password, so everybody who knows an id can use it."""
    trainee_id = str(trainee_id).strip().upper()
    if trainee_id not in TRAINEES:
        return None
    return {"trainee_id": trainee_id, "history": [], "errors": []}

def my_record(session):
    """Authorization: what may this session see? Only the record of its own trainee.
    Every tool gets its record here, so there is one place to check."""
    if not session or session.get("trainee_id") not in TRAINEES:
        raise PermissionError("no trainee is logged in")
    return TRAINEES[session["trainee_id"]]

def reset(session):
    """Forget the conversation, but stay logged in."""
    session["history"].clear()

def logout(session):
    """Forget the conversation and the trainee."""
    reset(session)
    session["trainee_id"] = None

# ---------------------------------------------------------------- dates
def next_month(day):
    # after December comes January of the next year
    if day.month == 12:
        return date(day.year + 1, 1, 1)
    return date(day.year, day.month + 1, 1)

def my_plan(session):
    # the rotations of the logged-in trainee, one after the other
    trainee = my_record(session)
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

def profile(session):
    """What the trainee sees after the login."""
    trainee = my_record(session)
    current = [r["department"] for r in my_plan(session) if r["start"] <= TODAY <= r["end"]]
    return {
        "Name": trainee["name"],
        "Trainee ID": session["trainee_id"],
        "Training start date": trainee["start"],
        "Current rotation": current[0] if current else "none today",
        "Remaining leave days": trainee["leave_total"] - trainee["leave_used"],
        "Training departments": ", ".join(trainee["departments"]),
    }

# ---------------------------------------------------------------- the form of each tool: its inputs
# extra="forbid": an input that is not in the form, such as trainee_id, is an error
class SearchPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=200, description="Short English words, for example: request leave")

class CheckLeave(BaseModel):
    model_config = ConfigDict(extra="forbid")
    start_date: str = Field(max_length=10, description="First day of the leave as YYYY-MM-DD. Empty text if there is no date.")
    days: int = Field(ge=0, le=365, description="Number of leave days. 0 if there is no number.")

class GetMyRotation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    department: Literal["current", "Internal Medicine", "Emergency", "Radiology", "Laboratory"] = Field(
        description="The department that the trainee names, or current.")

# ---------------------------------------------------------------- the tools
def search_policy(engine, query):
    # the sections that fit best, each one with its id and its text
    settings = engine["settings"]
    try:
        sections = search(engine["index"], query, settings["search"], settings["k"])
    except Exception as problem:
        # vector search needs the embedding service. Without it, BM25 still works on this computer
        engine["errors"].append("search: " + repr(problem))
        sections = search(engine["index"], query, "bm25", settings["k"])
    if not sections:
        return {"sections": [], "note": "Nothing found. Try other words."}
    return {"sections": sections}

def check_leave(session, start_date, days):
    trainee = my_record(session)
    remaining = trainee["leave_total"] - trainee["leave_used"]
    result = {"total": trainee["leave_total"], "used": trainee["leave_used"], "remaining": remaining, "rules": ["HOS-4"]}
    # only if the trainee said how many days
    if days > 0:
        result["enough_days"] = days <= remaining
        result["left_after_this_leave"] = max(remaining - days, 0)
        result["days_missing"] = max(days - remaining, 0)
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

def get_my_rotation(session, department):
    plan = my_plan(session)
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
            # the first one that has not started is the next one
            if "next_department" not in result:
                result["next_department"] = rotation["department"]
                result["next_starts"] = str(rotation["start"])
    if "department" not in result:
        result["note"] = "The trainee has no such rotation today."
    return result

# The function to run for each tool name, and the form of its inputs. A tool that is not here does not exist
FUNCTIONS = {"search_policy": search_policy, "check_leave": check_leave, "get_my_rotation": get_my_rotation}
FORMS = {"search_policy": SearchPolicy, "check_leave": CheckLeave, "get_my_rotation": GetMyRotation}

def make_tools(llm):
    # A name, one sentence about what comes back, and the form
    return [
        llm.tool(search_policy, SearchPolicy,
            description="Hospital rules that fit a question, with their ids: hours, leave, absence, rotations, letter, dress code, privacy, phones."),
        llm.tool(check_leave, CheckLeave,
            description="The leave balance of the logged-in trainee. With a date and days: is it enough, and is it early enough."),
        llm.tool(get_my_rotation, GetMyRotation,
            description="The dates of one rotation of the logged-in trainee, which one is next, and the end of the training."),
    ]

def use_tool(name, arguments, session, engine):
    # 1. is there such a tool?
    if name not in FUNCTIONS:
        return {"error": "There is no such tool. Tools: " + ", ".join(FUNCTIONS)}
    # 2. do the inputs fit the form?
    try:
        checked = FORMS[name].model_validate_json(arguments or "{}")
    except ValidationError as problem:
        mistake = problem.errors()[0]
        return {"error": "Wrong input at " + str(mistake["loc"]) + ": " + mistake["msg"]}
    # 3. run it. WE hand over the session here. The model cannot, because no form has a field for it
    inputs = checked.model_dump()
    try:
        if name == "search_policy":
            return search_policy(engine, **inputs)
        return FUNCTIONS[name](session, **inputs)
    except Exception as problem:
        # the details are for us. The model and the trainee only learn that it did not work
        engine["errors"].append(name + ": " + repr(problem))
        return {"error": "This tool does not work at the moment."}
