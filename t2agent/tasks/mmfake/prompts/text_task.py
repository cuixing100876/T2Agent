"""文本验证 sub-task 专用的 prompt。"""

from .shared import action_output_format

actions_text = '''Allowed actions:
(1) Wikipedia[entity], which searches the exact entity on Wikipedia and returns a summary or similar entities.
(2) Finish[answer], where answer must be one of: Finish[TEXT SUPPORT], Finish[TEXT REFUTE].

Text evidence rules:
- Use Finish[TEXT REFUTE] only when an Observation explicitly contradicts the news text.
- A failed search, ambiguous page, missing mention, low notability, or similar-entity list is not a contradiction.
- If a search is ambiguous, try one specific alias, title, or suggested entity when useful.
- If the text is a plain scene description or reasonable checks reveal no contradiction, use Finish[TEXT SUPPORT].'''

task_text = '''Task: Textual Veracity Distortion detection.
Focus only on knowledge-based information in the news text: public figures, events, institutions, places, dates, records, and scientific/common-sense facts.
Your job at each step is to choose the next evidence-seeking or finishing action.
''' + actions_text + '\n\n' + action_output_format

example1_text = '''Example A:
Previous trajectory:
News Text: Jake Davis who has been released from a young offender institution first appeared in court in 2011
Thought 1: The claim depends on the identity and legal history of Jake Davis.
Action 1: Wikipedia[Jake Davis]
Observation 1: Could not find Jake Davis. Similar: ['Topiary (hacktivist) (redirect from Jake Davis (hacker))', 'LulzSec'].

Correct next output:
Thought 2: The suggestion gives a specific alias, so I should search that page.
Action 2: Wikipedia[Topiary (hacktivist)]'''

example2_text = '''Example B:
Previous trajectory:
News Text: Banned food items at Hall Road Academy include crisps chocolate sweets and fizzy drinks.
Thought 1: The claim depends on a school food policy.
Action 1: Wikipedia[Hall Road Academy]
Observation 1: Could not find Hall Road Academy. Similar: ['Hall Cross Academy', 'Hall Road', 'Academy school'].

Correct next output:
Thought 2: The search is inconclusive, but it does not contradict the school policy claim.
Action 2: Finish[TEXT SUPPORT]'''

example3_text = '''Example C:
Previous trajectory:
News Text: Dying 78 Year Old CIA Agent Admits To Killing Marilyn Monroe.
Thought 1: The claim depends on Marilyn Monroe's documented death cause.
Action 1: Wikipedia[Death of Marilyn Monroe]
Observation 1: Marilyn Monroe died from a barbiturate overdose, and the death was ruled a probable suicide.

Correct next output:
Thought 2: The documented death cause contradicts the CIA-agent killing claim.
Action 2: Finish[TEXT REFUTE]'''

cot_prompt_text = task_text+'\n'\
    +"Few-shot next-step examples:\n\n"\
    +example1_text+'\n\n'\
    +example2_text+'\n\n' \
    + example3_text + '\n\n' \
    +"Current trajectory:\n{input}\n\nNow output the next step only:"

cot_prompt_feedback_text = "You are also an advanced reasoning agent that can improve based on self refection. " \
    + task_text + '\n' \
    + "Few-shot next-step examples:\n\n" \
    + example1_text + '\n\n' \
    + example2_text + '\n\n' \
    + example3_text + '\n\n' \
    + "Use the following failed trajectories only as cautionary notes. Do not copy their output format if it violates the two-line contract.\n\n"\
    +"{trajectories}\n"\
    +"Current trajectory:\n{input}\n\nNow output the next step only:"

value_task_text='''The trajectories are labeled by environmental observations about the situation, thoughts that can reason about the current situation and actions.\n'''\
    + actions_text + '\n\n' \
    +'''Given a news and a trajectory, evaluate its correctness and provide your reasoning and analysis in detail. Focus on the latest thought, action, and observation. Incomplete trajectories can be correct if the thoughts and actions so far are correct, even if the answer is not found yet. Do not generate additional thoughts or actions. Then at the last line conclude "Thus the correctness score is {s}", where s is an integer from 1 to 10.'''\

value_prompt_text = "Analyze the trajectories of a solution to a misinformation detection task. "\
    +value_task_text+'\n\n'\
    +"{input}"

value_prompt_feedback_text = "Analyze the trajectories of a solution to a misinformation detection task. "\
    +value_task_text+'\n\n'\
    + "{trajectories}" + '\n\n' \
    + "{input}"

value_prompt_reasoning_text ='''You are an advanced reasoning agent that can improve based on self refection.  Analyze the trajectories of your previous solutions to a misinformation detection task.'''\
    + value_task_text+'\n\n'\
    + "{input}"

value_prompt_reasoning_feedback_text = "Analyze the trajectories of a solution to a misinformation detection task. "\
    + value_task_text+'\n\n'\
    + "{trajectories}" + '\n\n' \
    + "{input}"

