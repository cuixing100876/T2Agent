import json
import gym
import logging
import numpy as np
import os
import re
from t2agent.tasks.mmfake.prompts import reward_prompt
from t2agent.search.lats import generate_prompt

from t2agent.utils.scoring import value_outputs_unwrap


# -------------------- MMFakeBench 任务包装器 --------------------
class MMFakeWrapper(gym.Wrapper):
    """MMFakeBench 数据集的高层级包装器。

    职责：
      1. 加载 JSON 数据集，提取 (text, fake_cls, gt_answers, image_path)；
      2. 在 ``reset`` 时按 idx 返回对应样本；
      3. 在 ``step`` 中调用底层 DetEnv 执行动作，并通过 LLM judge
         计算 reward；
      4. 提供 ``my_eval`` 将自由文本 answer 映射到 fake / real / invalid。
    """
    def __init__(self, env, args):
        super().__init__(env)
        self.root = args.dataset_root
        self.dataset_name = args.dataset_json
        self.reward_thred = args.reward_thred

        json_path = os.path.join(self.root, "source", self.dataset_name)
        with open(json_path, 'r', encoding="utf-8") as f:
            self.dataset = json.load(f)
        self.data = [(d['text'], d["fake_cls"], d['gt_answers'], d["image_path"]) for d in self.dataset]
        logging.info("loaded_dataset path=%s size=%s", json_path, len(self.data))
        self.data_idx = 0


    def reset(self, seed=None, return_info=False, options=None, idx=None):
        """
        重置环境时加载指定问题：
        1. 调用底层WikiEnv的reset
        2. 从数据集中选取问题
        3. 返回格式："Question: {问题内容}"
        """
        self.env.reset(seed=seed, return_info=return_info, options=options)  # 调用的是wikienv里面的reset
        try:
            self.env.step('')
        except (AttributeError, TypeError, gym.error.Error) as e:
            logging.warning("wrapper_reset_step_failed: %s", e)
        self.env.reset(seed=seed, return_info=return_info, options=options)
        self.data_idx = int(np.random.randint(len(self.data))) if idx is None else idx
        observation = (self.data[self.data_idx][0], self.data[self.data_idx][1], self.data[self.data_idx][2],
                       self.root + "/" + self.data[self.data_idx][3])
        return observation

    def _get_info(self):
        """返回当前 episode 的元信息（供 step 返回 info 字段使用）。"""
        return {
            "steps": self.steps,
            "answer": self.answer,
            "question": self.data[self.data_idx][0],

        }

    def my_eval(self, info):
        """将 LLM 输出的自由文本 answer 归一化为三类标签。

        映射规则：
          - fake: 含 "refute" / "mismatch"（如 TEXT REFUTE, IMAGE REFUTE,
            MISMATCH）→ 表示新闻存在伪造；
          - real: 含 "support" / "match"（如 TEXT SUPPORT, IMAGE SUPPORT,
            MATCH）→ 表示新闻可信；
          - invalid: 其余无法识别的输出。

        参数:
            info: dict，至少含 ``answer`` 键。

        返回:
            str: "fake" | "real" | "invalid"。
        """
        if info['answer'].lower() in ["text refute", "image refute", "mismatch"] or 'refute' in info[
                'answer'].lower() or 'refutes' in info['answer'].lower() or 'mismatch' in info['answer'].lower():
            return "fake"
        elif info['answer'].lower() in ["text support", "image support", "match"] or 'support' in info[
                'answer'].lower() or "supports" in info['answer'].lower() or ' match ' in info['answer'].lower():
            return "real"
        else:
            return "invalid"


    def get_reward(self, info, node, thought_line, action_line):
        """根据 answer 的语义与 LLM judge 置信度计算 reward。

        流程：
          1. 先用 ``my_eval`` 判断 answer 是否有效；
          2. 若有效，将完整轨迹 + Thought + Action 送入 judge LLM，
             让其给出 1-10 的 correctness score；
          3. 若 score >= reward_thred（默认 0.8，映射到 8/10）：
               - fake → reward = 1（终止，且标记为伪造）
               - real → reward = -1（子任务完成，但继续探索）
             若 score < reward_thred：
               - 返回 0.1 * score（微弱信号，鼓励继续搜索）

        参数:
            info: dict，含 ``answer``（LLM 输出的原始动作参数）。
            node: 当前节点，用于取 image_tensor 生成 judge prompt。
            thought_line: 当前节点的 Thought 文本。
            action_line: 当前节点的 Action 文本。

        返回:
            int | float: 1（确认伪造并终止）、-1（子任务完成）、
            0.1*score（置信度不足）、0（无效或异常）。
        """
        if info['answer'] is not None:
            eval_result = self.my_eval(info)
            if eval_result == "invalid":
                logging.warning("unsupported answer: %s", info['answer'])
                return 0
            from t2agent.models.registry import llm
            trajectory = generate_prompt(node)
            final_path = "\n".join(part for part in (trajectory, thought_line, action_line) if part)
            question = reward_prompt + "Input:\n" + final_path

            try:
                out_score = llm(question, role="judge", n=1, temperature=0)[0]
                score = max(1, min(10, value_outputs_unwrap(out_score)))
            except Exception as e:
                logging.warning("failed_to_generate_score: %s", e)
                return 0

            confidence = score / 10.0
            reward_threshold = float(self.reward_thred)
            if reward_threshold > 1:
                reward_threshold /= 10.0

            logging.debug("current_reward_score=%s", score)
            if confidence >= reward_threshold:
                if eval_result == "fake":
                    return 1
                if eval_result == "real":
                    return -1
                return 0

            return confidence
        else:
            return 0

    def step(self, actions, node):
        """
        扩展step功能：
        1. 执行原始环境动作
        2. 在done时自动计算评估指标
        3. 返回格式中添加正确答案信息
        """
        action, thought_line, action_line = actions
        obs, _, done, info = self.env.step(actions, node)  # 调用底层 env 执行 action
        if obs=="" or obs==None:
            logging.warning("no_valid_observation")
            obs = "Invalid or empty observation."
            done = True
            info = info or {}
            info["answer"] = None
        reward = self.get_reward(info, node, thought_line, action_line)  # 计算reward 看预测的结果是否等于真实结果
        if done:
            obs = f"Episode finished, reward = {reward}\n"
            info.update({"gt_answer": self.data[self.data_idx][1], "question_idx": self.data_idx})
        return obs, reward, done, info

    def __len__(self):
        """返回数据集样本总数（用于随机采样索引）。"""
        return len(self.data)
