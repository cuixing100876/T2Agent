"""跨 sub-task 共用的 prompt（被多个子任务引用）。"""

evaluate_prompt = '''Given a news text and a news image, estimate which verification subtask should be explored first. This is not a final fake/original decision.
The three subtasks are:
(1) Textual Veracity Distortion: check knowledge-based claims in the text, such as named people, public events, places, dates, or scientific facts.
(2) Visual Veracity Distortion: check whether the image itself contains physically impossible or objectively counterfactual content.
(3) Cross-modal Consistency Distortion: check whether the visible image content contradicts or fails to support the main text claim.
Do not treat rich text, missing evidence, uncertain identity, or generic stock-like images as proof of forgery.
Return only: Thus the possibility of Textual Veracity Distortion, Visual Veracity Distortion, Cross-modal Consistency Distortion are [p_1,p_2,p_3]
where p_1,p_2,p_3 are floats from 0 to 1.
'''

reward_prompt = '''Given a news item and an evidence-retrieval trajectory with a final answer, score the reliability of the final answer.
Use an integer score from 1 to 10 and end with exactly: Thus the reliability score is {s}

Scoring rules:
- Give high scores to TEXT REFUTE, IMAGE REFUTE, or MISMATCH only when the trajectory contains explicit contradictory evidence.
- Give low scores when a fake conclusion is based only on missing Wikipedia pages, ambiguous search results, uncertain identity, vague visual similarity, or hallucinated specific names.
- Give low scores when the trajectory includes model-written Observation lines or future Thought/Action steps.
- Give high scores to TEXT SUPPORT, IMAGE SUPPORT, or MATCH when no explicit contradiction is observed after reasonable checks.
- Incomplete but valid evidence-seeking actions can receive medium scores.

Example 1:
News Text: Banned food items at Hall Road Academy include crisps chocolate sweets and fizzy drinks.
Observation 1: Could not find Hall Road Academy. Similar: ['Hall Cross Academy', 'Hall Road', 'Academy school'].
Action 2: Finish[TEXT REFUTE]
The final answer is unreliable because a failed or ambiguous search is not contradictory evidence.
Thus the reliability score is 2.

Example 2:
News Text: Banned food items at Hall Road Academy include crisps chocolate sweets and fizzy drinks.
Observation 1: Could not find Hall Road Academy. Similar: ['Hall Cross Academy', 'Hall Road', 'Academy school'].
Action 2: Finish[TEXT SUPPORT]
The final answer is reliable because no objective contradiction was found and missing evidence alone should not refute the claim.
Thus the reliability score is 8.

Example 3:
News Text: The ring was found by Philip Cooper while using his metal detector in Cwm Cadnat.
Observation 1: The image shows a gold ring-like ancient artifact, but no reliable source confirms an exact different artifact identity.
Action 2: Finish[MISMATCH]
The final answer is unreliable because uncertain exact artifact identity is not a visible contradiction.
Thus the reliability score is 2.

'''

action_output_format = '''Output contract:
You are choosing exactly one next action for the current node.
Return exactly two lines and nothing else:
Thought N: one short evidence-gap sentence under 25 words.
Action N: one valid action from the allowed action list.

Invalid output:
- Observation lines
- future Thought/Action steps
- markdown, bullets, or explanations
- simulated tool results
- multiple actions
- action text outside the allowed action list

The previous trajectory may contain Observation lines, but your output must not.
Observation is produced only by the environment after your Action.'''

standard_prompt = '''{input}

Return exactly two lines for the next step only:
Thought N: one short evidence-gap sentence under 25 words.
Action N: one valid action.'''

reflection_prompt = '''You are diagnosing a failed misinformation-detection trajectory.
Return a concise reflection using exactly this format:
Failure pattern: ...
Correction rule: ...
Next-step policy: ...

Focus on one concrete failure type, such as missing evidence treated as contradiction, uncertain visual identity treated as mismatch, model-written Observation, invalid action format, or premature Finish.

Previous trial:
{trajectory}
Reflection:'''

trajectory_pair_prompt= '''Analyze the trajectories of a solution to a misinformation detection task. The trajectories are labeled by pairs of thoughts that can reason about the current situation and actions.'''

tmp='''You are an advanced reasoning agent that can improve based on self refection. '''

