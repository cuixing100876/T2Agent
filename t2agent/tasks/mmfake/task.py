from t2agent.tasks.mmfake.prompts import *
import logging
import random

max_token_length = 1047576

import os
class Task:
    def __init__(self):
        pass

    def __len__(self) -> int:
        pass

    def get_input(self, idx: int) -> str:
        pass

    def test_output(self, idx: int, output: str):
        pass

class TaskPrompt(Task):
    """MMFakeBench 专用 prompt 组装器。

    负责根据当前节点状态（sub_task、reflection 历史、失败轨迹）
    生成 actor / judge / reflection 三个角色所需的 prompt。
    所有方法均为 staticmethod，不依赖实例状态，方便在搜索循环中直接调用。
    """
    def __init__(self):
        """
        file: 一份文本文件，每一行是几句话
        """
        super().__init__()
        self.steps = 7
        self.stops = ['\nObservation:\n', None]
        self.value_cache = {}

    def __len__(self) -> int:
        return len(self.data)
    
    def get_input(self, idx: int) -> str:
        return self.data[idx]

    
    @staticmethod
    def standard_prompt_wrap(x, y='', node=None):
        """标准（非 CoT）prompt 包装：直接拼接输入与已有生成片段。"""
        return standard_prompt.format(input=x).strip()+"\n" + y

    @staticmethod
    def generate_self_reflection(z, question,node):
        """
        自反思生成器（核心改进机制）
        流程：
        1. 随机采样失败轨迹
        2. 生成反思prompt
        3. 调用GPT生成反思建议
        4. 构建反思映射表
        """
        reflection_mapping = []
        trajectories = ""

        sampled_items = random.sample(z, min(3, len(z)))
        failed_trajectories = "\n".join([f"{question}\n{traj}\n" for traj in z])
        failed_trajectories = [f"Question: {traj}" for traj in failed_trajectories.split("Question: ")[1:]]
        
        for traj in failed_trajectories:
            trajectories += traj
            
            reflect_prompt = reflection_prompt.format(trajectory=traj)
            
            from t2agent.models.registry import llm
            reflection = llm(reflect_prompt, role="reflection", n=1)
            
            trajectories += "Reflection: " + reflection[0] + "\n"
            
            reflection_mapping.append({
                'question': question,
                'trajectory': traj,
                'reflection': reflection[0]
            })

        return reflection_mapping

    @staticmethod
    def cot_prompt_wrap(x: str, y: str = '', reflection_mapping_list=None, node=None):
        """
        思维链（CoT）prompt生成器
        特点：
        - 自动处理token长度限制
        - 支持集成历史反思结果
        - 动态切换长短prompt模板
        """
        if reflection_mapping_list is None:
            reflection_mapping_list = []
        input = x.strip()+"\n" + y
        trajectories = ""
        if node.sub_task=="text":
            cot_prompt=cot_prompt_text
            cot_prompt_feedback=cot_prompt_feedback_text
        elif node.sub_task == "image":
            cot_prompt=cot_prompt_image
            cot_prompt_feedback = cot_prompt_feedback_image
        elif node.sub_task == "match":
            cot_prompt=cot_prompt_match
            cot_prompt_feedback = cot_prompt_feedback_match
        else:
            logging.warning("unknown_subtask=%s", node.sub_task)
            cot_prompt = cot_prompt_text
            cot_prompt_feedback = cot_prompt_feedback_text

        if reflection_mapping_list:
            for reflection_mapping in reflection_mapping_list:
                traj_with_reflection = reflection_mapping['trajectory'] + "FAILED TRAJECTORY\nReflection: " + reflection_mapping['reflection'] + "\n\n"
                trajectories += traj_with_reflection
            
            prompt = cot_prompt_feedback.format(trajectories=trajectories, input=input)

            return prompt
        else:
            prompt = cot_prompt.format(input=input)

            return prompt

    @staticmethod
    def value_prompt_wrap(x, y, z=None, reflections=None, node=None):
        """价值评估 prompt 生成器（供 judge LLM 打分用）。

        逻辑：
          - 若有失败轨迹 ``z`` 和对应反思 ``reflections``，则拼接为
            ``value_prompt_reasoning_feedback`` 格式，让 LLM 在已知
            错误案例的基础上做对比评估；
          - 若无失败轨迹，则使用简洁的 ``value_prompt_reasoning`` 格式。

        根据 ``node.sub_task``（text / image / match）自动切换对应
        的 prompt 模板，确保评估标准与子任务一致。

        参数:
            x: 原始 question（新闻文本）。
            y: 当前候选轨迹文本。
            z: 失败轨迹文本列表（可选）。
            reflections: 与 z 一一对应的反思映射列表（可选）。
            node: 当前节点，用于判断 sub_task 类型。

        返回:
            str: 组装好的 judge prompt。
        """
        if z is None:
            z = []
        if reflections is None:
            reflections = []
        if node.sub_task=="text":
            value_prompt_reasoning = value_prompt_reasoning_text
            value_prompt_reasoning_feedback = value_prompt_reasoning_feedback_text
        elif node.sub_task == "image":
            value_prompt_reasoning = value_prompt_reasoning_image
            value_prompt_reasoning_feedback = value_prompt_reasoning_feedback_image
        elif node.sub_task == "match":
            value_prompt_reasoning = value_prompt_reasoning_match
            value_prompt_reasoning_feedback = value_prompt_reasoning_feedback_match
        else:
            logging.warning("unknown_subtask=%s", node.sub_task)
            value_prompt_reasoning = value_prompt_reasoning_text
            value_prompt_reasoning_feedback = value_prompt_reasoning_feedback_text

        question = x.split('\n')[0]

        if len(z) != 0:
            failed_trajectories = ""
            
            for traj, ref in zip(z, reflections):
                failed_trajectories += f"{question}\n{traj}\nThis trajectory is incorrect as {ref['reflection']}\nThus the correctness score is 1\n"
            
            inp = x + y + "\nThis trajectory is "
            
            prompt = value_prompt_reasoning_feedback.format(s="", trajectories=failed_trajectories, input=inp)

        else:
            inp = y + "\nThis trajectory is "
            prompt = value_prompt_reasoning.format(s="", input=inp)
            
        return prompt
