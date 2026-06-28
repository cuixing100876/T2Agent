"""图像验证 sub-task 专用的 prompt。"""

from .shared import action_output_format

actions_image = '''Allowed actions:
(1) Detect[image], which asks the image-veracity detector whether the image violates objective facts.
(2) Finish[answer], where answer must be one of: Finish[IMAGE SUPPORT], Finish[IMAGE REFUTE].

Image evidence rules:
- Use Finish[IMAGE REFUTE] only for visible physical impossibility or an Observation that explicitly says the image violates objective facts.
- Do not refute because an image is staged, symbolic, stock-like, watermarked, low-quality, or lacks context.
- If the image depicts a physically plausible real-world scene and no contradiction is observed, use Finish[IMAGE SUPPORT].'''

task_image = '''Task: Visual Veracity Distortion detection.
Focus only on whether the news image itself contains physically impossible or objectively counterfactual content.
Your job at each step is to choose the next evidence-seeking or finishing action.
''' + actions_image + '\n\n' + action_output_format

example1_image = '''Example A:
Previous trajectory:
News Image: given
Thought 1: The image may contain a physically impossible event.
Action 1: Detect[image]
Observation 1: The image shows a dog with fire coming from its mouth, which violates objective facts.

Correct next output:
Thought 2: The detector reports a physically impossible scene.
Action 2: Finish[IMAGE REFUTE]'''

example2_image = '''Example B:
Previous trajectory:
News Image: given
Thought 1: The image appears to show a normal public scene.
Action 1: Detect[image]
Observation 1: The image conforms to objective facts and shows a person walking near a building.

Correct next output:
Thought 2: The scene is physically plausible and no objective visual contradiction is reported.
Action 2: Finish[IMAGE SUPPORT]'''

cot_prompt_image = task_image+'\n'\
    +"Few-shot next-step examples:\n\n"\
    +example1_image+'\n\n'\
    +example2_image+'\n\n'\
    +"Current trajectory:\n{input}\n\nNow output the next step only:"

cot_prompt_feedback_image = "You are also an advanced reasoning agent that can improve based on self refection. " \
    + task_image + '\n' \
    + "Few-shot next-step examples:\n\n" \
    + example1_image + '\n\n' \
    + example2_image + '\n\n' \
    + "Use the following failed trajectories only as cautionary notes. Do not copy their output format if it violates the two-line contract.\n\n"\
    +"{trajectories}\n"\
    +"Current trajectory:\n{input}\n\nNow output the next step only:"

value_task_image='''The trajectories are labeled by environmental observations about the situation, thoughts that can reason about the current situation and actions.\n'''\
    + actions_image + '\n\n' \
    +'''Given a news and a trajectory, evaluate its correctness and provide your reasoning and analysis in detail. Focus on the latest thought, action, and observation. Incomplete trajectories can be correct if the thoughts and actions so far are correct, even if the answer is not found yet. Do not generate additional thoughts or actions. Then at the last line conclude "Thus the correctness score is {s}", where s is an integer from 1 to 10.'''\

value_prompt_image = "Analyze the trajectories of a solution to a misinformation detection task. "\
    +value_task_image+'\n\n'\
    +"{input}"

value_prompt_feedback_image = "Analyze the trajectories of a solution to a misinformation detection task. "\
    +value_task_image+'\n\n'\
    + "{trajectories}" + '\n\n' \
    + "{input}"

value_prompt_reasoning_image ='''You are an advanced reasoning agent that can improve based on self refection.  Analyze the trajectories of your previous solutions to a misinformation detection task.'''\
    + value_task_image+'\n\n'\
    + "{input}"

value_prompt_reasoning_feedback_image = "Analyze the trajectories of a solution to a misinformation detection task. "\
    + value_task_image+'\n\n'\
    + "{trajectories}" + '\n\n' \
    + "{input}"

