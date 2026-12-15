"""Ready-made helpers for the orchestration lab: the two tools and the parsers for model replies.

You do not have to read this file to do the lab. The notebook says what each function returns.
If you are curious how the tools and the parsers work, every part is explained here.

Every function has small examples in its description. A line that starts with >>> is a call,
and the line below it is what the call returns. You can try each call in a notebook cell.
"""
import json
import re

# The seven invented pages about Northport library. After loading, PAGES is a dictionary:
# page id -> {"title": ..., "text": ...}. One page also has the entry "moved": true.
with open("data/pages.json", encoding="utf-8") as f:
    PAGES = json.load(f)


# ---------------------------------------------------------------------------
# The two tools. Both take a string and return a string, also in the error case.
# ---------------------------------------------------------------------------

def search(query):
    """Keyword search: ids and titles of the best hits, at most three.

    Examples:
    >>> search("opening hours")
    'Hits: opening-hours (Northport library: opening hours)'
    >>> search("zebra")
    'No hits. Try other words.'
    """
    words = query.lower().split()
    # Score of a page = how often the words of the query occur in its title and text.
    scores = {}
    for page_id, page in PAGES.items():
        text = (page["title"] + " " + page["text"]).lower()
        scores[page_id] = sum(text.count(word) for word in words)
    # The three page ids with the highest score.
    best = sorted(scores, key=scores.get, reverse=True)[:3]
    # Pages with the score 0 contain none of the words and are left out.
    hits = [f"{page_id} ({PAGES[page_id]['title']})" for page_id in best if scores[page_id] > 0]
    # The search returns only ids and titles. To read a page, the agent needs the tool fetch.
    return "Hits: " + " | ".join(hits) if hits else "No hits. Try other words."


def fetch(page_id):
    """The text of one page, or a text that starts with ERROR.

    Examples ([:44] keeps only the first 44 characters, so that the example stays short):
    >>> fetch("opening-hours")[:44]
    'Monday to Friday 9 to 18, Saturday 10 to 14.'
    >>> fetch("lending-statistics")
    "ERROR: the page 'lending-statistics' has moved. Search for another page."
    >>> fetch("no-such-page")
    "ERROR: no page with the id 'no-such-page'. Use an id from a search result."
    """
    # A tool does not raise an exception for a wrong input. It returns the error as text,
    # so that the model can read it as an observation and choose another action.
    if page_id not in PAGES:
        return f"ERROR: no page with the id '{page_id}'. Use an id from a search result."
    # One page is marked as moved. It is the prepared obstacle of the lab: a plan that fetches it fails.
    if PAGES[page_id].get("moved"):
        return f"ERROR: the page '{page_id}' has moved. Search for another page."
    return PAGES[page_id]["text"]


# The tool table: the runtime uses it to run the tool whose name the model wrote.
TOOLS = {"search": search, "fetch": fetch}


# ---------------------------------------------------------------------------
# Reading a ReAct reply. The model writes plain text, for example:
#
#     Thought: I need the lending figures.
#     Action: search["Northport lending"]
#
# or, at the end of a run:
#
#     Thought: Printed books are ahead.
#     Answer: Not supported. The report counts more printed books.
#
# The runtime has to find the decision in this text. It does so with two regular
# expressions, which are used as follows:
#
# 1. The pattern is the string after "re.compile(" in the code below (the r marks a raw
#    string). We wrote it for this lab, to fit the format that the system prompt of the
#    notebook (REACT_PROMPT) asks the model to keep.
# 2. re.compile(pattern) builds a pattern object of Python's module re from this string.
#    The variables ACTION_RE and ANSWER_RE hold these objects. They are not functions and
#    nothing is searched yet.
# 3. The search happens in parse_step, with the method search of the pattern object:
#        match = ACTION_RE.search(text)
#    It goes through the text and returns a match object for the first place that fits
#    the pattern, or None if no place fits.
# 4. The parts of the pattern in round brackets are groups. match.group(1) returns the piece
#    of the text that fitted the first pair of brackets, match.group(2) the second, and
#    match.start() the position in the text where the fitting place begins.
#
#    >>> match = ACTION_RE.search('Thought: I need figures.\nAction: search["Northport lending"]')
#    >>> match.group(1), match.group(2)
#    ('search', 'Northport lending')
#    >>> print(ACTION_RE.search('I am not sure what to do.'))
#    None
# ---------------------------------------------------------------------------

# The correcting observation for a reply that does not keep the ReAct format.
FORMAT_HINT = 'Invalid format. Write Thought: ... and Action: search["x"], Action: fetch["id"] or Answer: ...'

# The pattern for an action line such as   Action: search["Northport lending"]
# piece by piece:
#   Action:          the literal text
#   \W*              any number of characters that are not letters, digits or "_" (spaces, "*", ...).
#                    This also accepts "Action:search[...]" and "**Action:** search[...]".
#   (search|fetch)   group 1, the tool
#   \[               the opening square bracket
#   ["']?            an optional quotation mark. Models sometimes forget the quotation marks.
#   (.+?)            group 2, the argument. It is non-greedy, so it ends at the first
#                    closing part that follows.
#   ["']?\]          an optional quotation mark and the closing square bracket
# Unlike the pattern for answers below, this pattern is not tied to the start of a line.
# This line builds a reusable pattern object from the pattern string and stores it under the
# name ACTION_RE (RE = regular expression). It searches nothing yet. parse_step later calls
# ACTION_RE.search(text) to look for an action line in a model reply.
ACTION_RE = re.compile(r'''Action:\W*(search|fetch)\[["']?(.+?)["']?\]''')

# The pattern for an answer line such as   Answer: Not supported. The report counts more.
# piece by piece:
#   ^                the start of a line. With re.M (multi-line mode) every line of the text
#                    counts, not only the first. So the word "Answer:" in the middle of a
#                    Thought line ("Thought: The Answer: is unclear") is not taken as an answer.
#   \W*              as above. Accepts "**Answer:**".
#   Answer:\W*       the literal text, then spaces and the like (also a line break)
#   (.+)             group 1, the answer text: from its first letter or digit to the end of that line
# For the example line, ANSWER_RE.search(text).group(1) is  Not supported. The report counts more.
# As above, for answer lines.
ANSWER_RE = re.compile(r'^\W*Answer:\W*(.+)', re.M)


def parse_step(text):
    """Find the model's decision in a ReAct reply. Returns (kind, tool, argument).

    kind is "action", "answer" or "invalid".

    A special case: a model sometimes writes an Action line and, in the same reply, an
    Answer line below it, for example

        Thought: I look at the annual report.
        Action: fetch["annual-report"]
        Answer: Supported.

    When the model wrote this reply, no tool had run yet. The model has not read the page,
    so this answer is a guess. parse_step therefore returns the action, the runtime runs
    the tool, and the answer in this reply is ignored. An answer counts only if no action
    (the text Action: search[...] or Action: fetch[...], anywhere in the reply) stands before it.

    Examples:
    >>> parse_step('Action: fetch["annual-report"]')
    ('action', 'fetch', 'annual-report')
    >>> parse_step('Answer: Not supported. The report counts more printed books.')
    ('answer', None, 'Not supported. The report counts more printed books.')
    >>> parse_step('I am not sure what to do.')
    ('invalid', None, None)
    """
    # Two match objects, or None where the pattern fits nowhere in the reply.
    action, answer = ACTION_RE.search(text), ANSWER_RE.search(text)
    # The action counts if there is no answer, or if the action stands before the answer
    # (the special case above).
    if action and (answer is None or action.start() < answer.start()):
        return "action", action.group(1), action.group(2)
    if answer:
        return "answer", None, answer.group(1).strip()
    return "invalid", None, None


# ---------------------------------------------------------------------------
# Plan-and-execute. The planner is asked for a JSON list of steps, for example:
#
#     [{"tool": "search", "input": "Northport lending"}, {"tool": "fetch", "input": "annual-report"}]
# ---------------------------------------------------------------------------

def parse_plan(text):
    """Turn the planner's reply into a list of plan steps. An empty list if it is not valid JSON.

    Examples (the reply is text, the result is a Python list that code can walk through):
    >>> parse_plan('Here is my plan: [{"tool": "search", "input": "Northport lending"}]')
    [{'tool': 'search', 'input': 'Northport lending'}]
    >>> parse_plan('I cannot plan this.')
    []
    """
    # A model sometimes writes a sentence before or after the list, so only the part from
    # the first "[" to the last "]" is parsed.
    try:
        plan = json.loads(text[text.find("["):text.rfind("]") + 1])
    except ValueError:   # not valid JSON
        return []
    # Valid JSON can still be something other than a list. Then the plan counts as empty.
    return plan if isinstance(plan, list) else []


def run_step(step):
    """Run the tool of one plan step. A step that is not valid gives a text that starts with ERROR.

    Examples:
    >>> run_step({"tool": "search", "input": "opening hours"})
    'Hits: opening-hours (Northport library: opening hours)'
    >>> run_step({"tool": "delete"})
    "ERROR: invalid step {'tool': 'delete'}. A step needs a tool (search or fetch) and an input."
    """
    # The plan was written by a model, so the executor checks every step before it runs it:
    # the step must be a dictionary, and its tool must be a string and one of the names in TOOLS.
    if not isinstance(step, dict) or not isinstance(step.get("tool"), str) or step["tool"] not in TOOLS:
        return f"ERROR: invalid step {step}. A step needs a tool (search or fetch) and an input."
    # A missing input becomes an empty string.
    return TOOLS[step["tool"]](str(step.get("input", "")))
