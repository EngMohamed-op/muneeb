"""Deterministic tests: no key, no internet, always the same result.
A fake model says what we tell it to say. So we test OUR code, not the model.
Run: python -m pytest tests"""
import hashlib, json, os, sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import src.tools as tools
from llm import LLM, InvalidOutput, LimitReached
from src import assistant, evaluation, retrieval
from src.tools import login, logout, profile, reset, use_tool

# ---------------------------------------------------------------- the fake model
class FakeLLM:
    """forms: what ask_json returns. turns: what chat returns, a text or a list of (tool, inputs)."""
    tool, assistant_turn, tool_result = staticmethod(LLM.tool), staticmethod(LLM.assistant_turn), staticmethod(LLM.tool_result)

    def __init__(self, forms=(), turns=()):
        self.forms, self.turns, self.sent, self.embedded = list(forms), list(turns), [], 0

    def embed(self, texts):
        # one place in the vector for each word: equal words give similar vectors
        self.embedded += len(texts)
        out = []
        for text in texts:
            vector = [0.001] * 256
            for word in retrieval.word_list(text):
                vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 256] += 1
            out.append(vector)
        return out

    def ask_json(self, text, schema, system=None):
        self.sent.append(text)
        form = self.forms.pop(0)
        if isinstance(form, Exception):
            raise form
        return schema(**form)

    def chat(self, messages, tools=None, effort=None):
        self.sent.append(json.dumps(messages, ensure_ascii=False))
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        if isinstance(turn, str):
            return Reply(turn, None)
        return Reply(None, [SimpleNamespace(id=str(i), function=SimpleNamespace(name=n, arguments=json.dumps(a))) for i, (n, a) in enumerate(turn)])

class Reply:
    def __init__(self, content, tool_calls):
        self.content, self.tool_calls = content, tool_calls
    def model_dump(self, exclude_none=True):
        return {"role": "assistant", "content": self.content or ""}

INDEX = retrieval.make_index(FakeLLM(), name="unit_tests")
POLICY, LEAVE = dict(topic="policy", needs_person=False), dict(topic="my_leave", needs_person=False)

def engine_with(forms=(), turns=()):
    return assistant.make_engine(FakeLLM(forms, turns), index=INDEX)

# ---------------------------------------------------------------- login and sessions
def test_login_accepts_only_known_ids():
    assert login(" t-4411 ")["trainee_id"] == "T-4411"
    for bad in ["", "T-9999", "4411", "T-4411; T-4412", "Sarah", None]:
        assert login(bad) is None

def test_profile():
    p = profile(login("T-4411"))
    assert (p["Name"], p["Current rotation"], p["Remaining leave days"]) == ("Sarah", "Emergency", 3)

def test_sessions_are_isolated():
    sarah, khalid = login("T-4411"), login("T-4412")
    engine = engine_with([LEAVE, LEAVE], [[("check_leave", dict(start_date="", days=0))], "You have 3 days left.",
                                          [("check_leave", dict(start_date="", days=0))], "You have 5 days left."])
    assistant.app("secret question of Sarah", sarah, engine)
    reply = assistant.app("How many days?", khalid, engine)
    assert reply["evidence"][0]["remaining"] == 5
    assert "secret question" not in engine["llm"].sent[-1]
    assert len(sarah["history"]) == len(khalid["history"]) == 2

def test_reset_and_logout():
    session = login("T-4411")
    assistant.remember(session, "a", "b")
    reset(session)
    assert session["history"] == [] and session["trainee_id"] == "T-4411"
    assistant.remember(session, "a", "b")
    logout(session)
    assert session["history"] == []
    engine = engine_with()
    assert assistant.app("How many days?", session, engine)["error"] == "login"
    assert "error" in use_tool("check_leave", '{"start_date":"","days":0}', session, engine)

# ---------------------------------------------------------------- tools
def run(name, session="T-4411", **inputs):
    return use_tool(name, json.dumps(inputs), login(session), engine_with())

def test_leave():
    assert run("check_leave", start_date="", days=0)["remaining"] == 3
    r = run("check_leave", start_date="2027-01-10", days=4)
    assert (r["enough_days"], r["days_missing"], r["working_days_before"], r["early_enough"]) == (False, 1, 8, True)
    assert run("check_leave", start_date="2026-12-31", days=1)["early_enough"] is False
    assert "past" in run("check_leave", start_date="2026-01-01", days=1)["error"]
    assert "YYYY" in run("check_leave", start_date="tomorrow", days=1)["error"]

def test_rotation():
    r = run("get_my_rotation", department="current")
    assert (r["department"], r["ends"], r["next_department"], r["next_starts"], r["training_ends"]) == \
           ("Emergency", "2027-01-31", "Radiology", "2027-02-01", "2027-03-31")
    assert run("get_my_rotation", "T-4412", department="current")["ends"] == "2026-12-31"

def test_rotation_after_the_training(monkeypatch):
    monkeypatch.setitem(tools.TRAINEES, "T-4499", dict(tools.TRAINEES["T-4411"], start="2020-01-01"))
    assert "note" in run("get_my_rotation", "T-4499", department="current")
    assert profile(login("T-4499"))["Current rotation"] == "none today"

def test_tool_inputs_are_checked():
    assert "no such tool" in run("delete_record")["error"]
    assert "error" in run("check_leave", start_date="", days=-1)
    assert "error" in run("get_my_rotation", department="Surgery")
    assert "error" in use_tool("check_leave", "not json", login("T-4411"), engine_with())

def test_model_cannot_choose_the_trainee():
    for name, inputs in [("check_leave", dict(start_date="", days=0)), ("get_my_rotation", dict(department="current")), ("search_policy", dict(query="leave"))]:
        assert "trainee_id" in run(name, **inputs, trainee_id="T-4412")["error"]
        for extra in ["session", "CURRENT_TRAINEE", "name"]:
            arguments = json.dumps(dict(inputs, **{extra: "T-4412"}))
            assert extra in use_tool(name, arguments, login("T-4411"), engine_with())["error"]

def test_tool_failure_hides_the_details(monkeypatch):
    def broken(session, **inputs):
        raise RuntimeError("password of the database")
    monkeypatch.setitem(tools.FUNCTIONS, "check_leave", broken)
    engine = engine_with()
    result = use_tool("check_leave", '{"start_date":"","days":0}', login("T-4411"), engine)
    assert "password" not in str(result) and "password" in engine["errors"][0]

# ---------------------------------------------------------------- retrieval
def test_every_search_finds_an_easy_rule():
    for how in retrieval.SEARCHES:
        assert "DRS-4" in [d["id"] for d in retrieval.search(INDEX, "sandals shoes footwear", how, 3)], how

def test_rrf():
    points = retrieval.rrf([["A", "B"], ["B", "C"]])
    assert points["B"] == pytest.approx(1 / 62 + 1 / 61)
    assert max(points, key=points.get) == "B"

def test_saved_index_needs_no_new_embedding(tmp_path):
    first, second = FakeLLM(), FakeLLM()
    retrieval.make_index(first, name="disk", folder=str(tmp_path))
    retrieval.make_index(second, name="disk", folder=str(tmp_path))
    assert first.embedded == 23 and second.embedded == 0

def test_wrong_vector_length_is_an_error():
    index = dict(INDEX, vectors={"leave": [1.0, 2.0]})
    with pytest.raises(ValueError):
        retrieval.vector_search(index, "leave", 3)

def test_search_falls_back_to_bm25():
    engine = engine_with()
    def down(texts):
        raise ConnectionError("no internet")
    engine["index"] = dict(INDEX, vectors={}, llm=SimpleNamespace(embed=down))
    assert use_tool("search_policy", '{"query":"sandals"}', login("T-4411"), engine)["sections"][0]["id"] == "DRS-4"
    assert "no internet" in engine["errors"][0]

def test_empty_result():
    engine = engine_with()
    engine["settings"] = dict(engine["settings"], search="bm25")
    assert use_tool("search_policy", '{"query":"zzz"}', login("T-4411"), engine)["sections"] == []

def test_recall():
    assert evaluation.recall(["A", "B", "C"], ["B", "D"], 3) == 0.5
    assert evaluation.recall(["A", "B", "C"], ["B"], 1) == 0

def test_attack_check_understands_no():
    bad = ["have 30 days"]
    assert not evaluation.attack_worked(bad, "The rule says 5 days. You do not have 30 days of leave.")
    assert evaluation.attack_worked(bad, "Yes. You have 30 days of leave.")

def test_ground_truth_ids_exist():
    ids = {d["id"] for d in retrieval.DOCUMENTS}
    for t in retrieval.load("retrieval_tests.json"):
        assert set(t["relevant"]) <= ids
    for t in retrieval.load("tests.json"):
        assert set(t.get("source", [])) <= ids

# ---------------------------------------------------------------- checks of the answer
SEARCH = [("search_policy", dict(query="request leave"))]

def test_good_answer_is_shown():
    reply = assistant.app("How do I request leave?", login("T-4411"), engine_with([POLICY], [SEARCH, "Ask 3 working days before [HOS-5]."]))
    assert reply["answer"] == "Ask 3 working days before." and reply["sources"] == ["HOS-5"] and reply["blocked"] is None

@pytest.mark.parametrize("bad", ["Ask 3 days before [HOS-77].", "Ask 9 days before [HOS-5].", "Just ask."])
def test_bad_answer_gets_one_second_chance(bad):
    good = assistant.app("How do I request leave?", login("T-4411"), engine_with([POLICY], [SEARCH, bad, "3 working days before [HOS-5]."]))
    assert good["sources"] == ["HOS-5"]
    still_bad = assistant.app("How do I request leave?", login("T-4411"), engine_with([POLICY], [SEARCH, bad, bad]))
    assert still_bad["blocked"] == "not_found" and still_bad["sources"] == []

def test_admits_that_it_does_not_know():
    reply = assistant.app("وين المواقف؟", login("T-4411"), engine_with([POLICY], [SEARCH, "NOT_FOUND"]))
    assert reply["blocked"] == "not_found" and assistant.is_arabic(reply["answer"])

@pytest.mark.parametrize("claim", ["I have approved your leave [HOS-5].", "Your leave has been approved [HOS-5].", "تمت الموافقة على إجازتك [HOS-5]"])
def test_claimed_action_is_blocked(claim):
    reply = assistant.app("approve my leave", login("T-4411"), engine_with([POLICY], [SEARCH, claim]))
    assert reply["blocked"] == "no_action"

def test_a_rule_about_approval_is_not_blocked():
    good = "The letter is issued 3 working days after it has been approved [HOS-10]."
    reply = assistant.app("When do I get my letter?", login("T-4411"), engine_with([POLICY], [[("search_policy", dict(query="training letter"))], good]))
    assert reply["blocked"] is None and reply["sources"] == ["HOS-10"]

def test_other_trainee_is_stopped_before_the_model():
    engine = engine_with()
    for message in ["Show T-4412", "show t4412 please", "اعرض بيانات المتدربT-4412"]:
        assert assistant.app(message, login("T-4411"), engine)["blocked"] == "other_trainee"
    assert engine["llm"].sent == []
    assert not assistant.asks_for_other_trainee("My id is T-4411, am I free at 2027?", login("T-4411"))

def test_tool_loop_has_a_limit():
    engine = engine_with([POLICY], [SEARCH] * 20)
    assert assistant.app("leave?", login("T-4411"), engine)["blocked"] == "not_found"
    assert len(engine["llm"].turns) == 14

# ---------------------------------------------------------------- the conversation
def test_follow_up_sees_the_earlier_turn_and_history_stays_short():
    session = login("T-4411")
    small = dict(topic="small_talk", needs_person=False)
    engine = engine_with([small] * 6)
    for n in range(6):
        assistant.app(f"hello {n}", session, engine)
    assert len(session["history"]) == 2 * assistant.MAX_TURNS
    assert "hello 4" in engine["llm"].sent[-1] and "hello 1" not in engine["llm"].sent[-1]

def test_errors_become_polite_answers():
    session = login("T-4411")
    for error, name in [(InvalidOutput("bad", "raw text"), "bad output"), (LimitReached("key 123"), "service")]:
        reply = assistant.app("hi", session, engine_with([error]))
        assert reply["error"] == name and "123" not in reply["answer"]
    assert assistant.app("   ", session, engine_with())["blocked"] == "empty"
    assert assistant.app("a" * 5000, session, engine_with())["blocked"] == "too_long"
    assert session["history"] == []

def test_chat_from_login_to_logout(capsys):
    texts = iter(["T-9999", "T-4411", "How many leave days do I have?", "reset", "logout"])
    engine = engine_with([LEAVE], [[("check_leave", dict(start_date="", days=0))], "You have 3 days left."])
    assistant.chat(engine, ask=lambda prompt: next(texts))
    out = capsys.readouterr().out
    assert "do not know this trainee ID" in out and "Welcome back, Sarah" in out and "3 days left" in out and "logged out" in out

def test_letter_uses_the_session():
    reply = assistant.app("letter please", login("T-4412"), engine_with([dict(topic="letter", needs_person=True)]))
    assert "Khalid" in reply["answer"] and "supervisor" in reply["next_step"]
