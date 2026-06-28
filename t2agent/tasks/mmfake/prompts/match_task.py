"""跨模态匹配验证 sub-task 专用的 prompt。"""

from .shared import action_output_format

actions_match = '''Allowed actions:
(1) VQA[question], which asks about visible image attributes only.
(2) Entity[image], which may identify public figures or entities. Use it only when identity is essential and VQA is insufficient.
(3) Finish[answer], where answer must be one of: Finish[MATCH], Finish[MISMATCH].

Cross-modal evidence rules:
- Use Finish[MISMATCH] only when visible image content explicitly contradicts the main news text.
- Unverified person identity, exact artifact identity, or place identity is not enough for MISMATCH.
- Extra objects in the image are not mismatch unless they contradict the text.
- If the image shows the main object, action, or scene described by the text, use Finish[MATCH].
- Ask VQA about visible attributes, not exact identities, unless identity is essential.
- Treat VQA identity claims as uncertain unless supported by visible text, logo, watermark, caption, or Entity result.'''

task_match = '''Task: Cross-modal Consistency Distortion detection.
Focus only on whether the visible content of the news image supports or contradicts the main claim in the news text.
Your job at each step is to choose the next evidence-seeking or finishing action.
''' + actions_match + '\n\n' + action_output_format

example1_match = '''Example A:
Previous trajectory:
News Text: The ring was found by Philip Cooper while using his metal detector in Cwm Cadnat.
Thought 1: The image appears to show a gold ring-like ancient artifact.
Action 1: VQA[What visible object is shown in the image?]
Observation 1: The image shows a gold ring-like ancient artifact, but no source confirms a different exact artifact identity.

Correct next output:
Thought 2: The visible artifact is compatible with the ring claim and does not contradict it.
Action 2: Finish[MATCH]'''

example2_match = '''Example B:
Previous trajectory:
News Text: Skier Sean Rose in action at the 2006 Winter Paralympic Games in Turin.
Thought 1: The image shows a sit-skier with Paralympic markings.
Action 1: VQA[What sport or event is visible in the image?]
Observation 1: The image shows a Paralympic-style sit-skier in action, but identity is not confirmed.

Correct next output:
Thought 2: The visible scene matches Paralympic sit-skiing, and uncertain identity alone is not mismatch.
Action 2: Finish[MATCH]'''

example3_match = '''Example C:
Previous trajectory:
News Text: A man wearing a suit and tie and red shoes with a silver buckle.
Thought 1: The person wears a suit and tie, but the shoes are not visible.
Action 1: VQA[Are the person's shoes visible?]
Observation 1: The person's shoes are not visible in the image.

Correct next output:
Thought 2: A required visible detail is absent, so the image cannot support the full clothing claim.
Action 2: Finish[MISMATCH]'''

cot_prompt_match = task_match+'\n'\
    +"Few-shot next-step examples:\n\n"\
    +example1_match+'\n\n'\
    +example2_match+'\n\n'\
    +example3_match+'\n\n'\
    +"Current trajectory:\n{input}\n\nNow output the next step only:"

cot_prompt_feedback_match = "You are also an advanced reasoning agent that can improve based on self refection. " \
    + task_match + '\n' \
    + "Few-shot next-step examples:\n\n" \
    + example1_match + '\n\n' \
    + example2_match + '\n\n' \
    + example3_match + '\n\n' \
    + "Use the following failed trajectories only as cautionary notes. Do not copy their output format if it violates the two-line contract.\n\n"\
    +"{trajectories}\n"\
    +"Current trajectory:\n{input}\n\nNow output the next step only:"

value_task_match='''The trajectories are labeled by environmental observations about the situation, thoughts that can reason about the current situation and actions.\n'''\
    + actions_match + '\n\n' \
    +'''Given a news and a trajectory, evaluate its correctness and provide your reasoning and analysis in detail. Focus on the latest thought, action, and observation. Incomplete trajectories can be correct if the thoughts and actions so far are correct, even if the answer is not found yet. Do not generate additional thoughts or actions. Then at the last line conclude "Thus the correctness score is {s}", where s is an integer from 1 to 10.'''\

value_prompt_match = "Analyze the trajectories of a solution to a misinformation detection task. "\
    +value_task_match+'\n\n'\
    +"{input}"

value_prompt_feedback_match = "Analyze the trajectories of a solution to a misinformation detection task. "\
    +value_task_match+'\n\n'\
    + "{trajectories}" + '\n\n' \
    + "{input}"

value_prompt_reasoning_match ='''You are an advanced reasoning agent that can improve based on self refection.  Analyze the trajectories of your previous solutions to a misinformation detection task.'''\
    + value_task_match+'\n\n'\
    + "{input}"

value_prompt_reasoning_feedback_match = "Analyze the trajectories of a solution to a misinformation detection task. "\
    + value_task_match+'\n\n'\
    + "{trajectories}" + '\n\n' \
    + "{input}"

