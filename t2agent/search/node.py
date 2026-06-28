"""搜索树的基础数据结构。

本模块承载 MCTS 的核心数据结构（``Node``），加上几个对节点树的纯函数
walker。除 numpy（UCT 计算需要）外没有任何依赖，所以代码库任何一层都
可以放心 import——包括 ``t2agent.env`` / ``t2agent.tools`` 等。

把 Node 从 ``lats.py`` 抽出来，是为了让别的模块（如 detenv）能引用
``Node`` 而不用同时拉进搜索算法和它的一大堆重 import（openai、hotpot
prompts、model client 全局）。
"""

import logging

import numpy as np


class Node:
    """MCTS 搜索树节点。

    每个节点代表一个状态（thought + action + observation），并携带
    该样本对应的图片信息（path / tensor / size）以及子任务类型
    （text / image / match）。UCT 相关字段（visits / value）供
    ``mcts.select_node`` 做树策略选择。
    """
    def __init__(self, state, question, image_path, image_tensor, image_size, parent=None, sub_task=None):
        """初始化节点。

        参数:
            state: dict，含 thought / action / observation；None 时自动初始化为空字典。
            question: 当前子任务的 question 文本（随 sub_task 不同而变化）。
            image_path: 图片文件路径。
            image_tensor: base64 编码的图片字符串（供多模态 LLM 使用）。
            image_size: 图片尺寸（当前未使用，保留接口统一性）。
            parent: 父节点；None 表示根节点。
            sub_task: 子任务类型（"text" / "image" / "match" / None）。
        """
        self.state = {'thought': '', 'action': '', 'observation': ''} if state is None else state
        self.parent = parent
        self.question = question
        self.image_path = image_path
        self.image_tensor = image_tensor
        self.image_size = image_size
        self.sub_task = sub_task
        self.children = []
        self.visits = 0
        self.value = 0
        self.depth = 0 if parent is None else parent.depth + 1
        self.is_terminal = False
        self.is_subtask_terminal = False
        self.reward = 0
        self.exhausted = False  # 所有 children 都 terminal 时置 True
        self.em = 0  # Exact match，评测指标

    def show(self):
        """将节点全部属性写入日志。"""
        logging.info("Node Attributes:")
        logging.info(f"  state: {self.state}")
        if self.parent:
            logging.info(f"  parent: <Node object with state: {self.parent.state}>")
        else:
            logging.info("  parent: None")
        logging.info(f"  question: {self.question}")
        logging.info(f"  image_path: {self.image_path}")
        logging.info(f"  image_tensor: {'<tensor object>' if self.image_tensor is not None else 'None'}")
        logging.info(f"  image_size: {self.image_size}")
        logging.info(f"  sub_task: {self.sub_task}")
        logging.info(f"  children: {[f'<Node object with state: {child.state}>' for child in self.children]}")
        logging.info(f"  visits: {self.visits}")
        logging.info(f"  value: {self.value}")
        logging.info(f"  depth: {self.depth}")
        logging.info(f"  is_terminal: {self.is_terminal}")
        logging.info(f"  is_subtask_terminal: {self.is_subtask_terminal}")
        logging.info(f"  reward: {self.reward}")
        logging.info(f"  exhausted: {self.exhausted}")
        logging.info(f"  em: {self.em}")

    def uct(self):
        """计算 UCT（Upper Confidence Bound applied to Trees）分数。

        公式：
          - visits == 0 时：value + sqrt(2 * log(parent_visits + 1) / 1)
          - visits > 0 时：(value / visits) + sqrt(2 * log(parent_visits + 1) / visits)

        返回值越大，表示该节点越值得探索（兼顾历史价值与探索 bonus）。
        """
        if self.visits == 0:
            return self.value + np.sqrt(2 * np.log(self.parent.visits + 1) / (self.visits + 1))
        return self.value / self.visits + np.sqrt(2 * np.log(self.parent.visits + 1) / (self.visits + 1))

    def __str__(self):
        """返回节点的单行摘要字符串（用于轨迹拼接与日志）。"""
        return f"Node(depth={self.depth}, value={self.value:.2f}, visits={self.visits}, thought={self.state['thought']}, action={self.state['action']}, observation={self.state['observation']})"

    def to_dict(self):
        """将节点序列化为字典（JSON 持久化用）。

        ``parent`` 字段只存父节点 depth，避免 parent / children 之间
        的循环引用导致递归序列化。
        """
        return {
            'state': self.state,
            'question': self.question,
            'parent': self.parent.depth if self.parent is not None else None,
            'children': [child.to_dict() for child in self.children],
            'visits': self.visits,
            'value': self.value,
            'depth': self.depth,
            'is_terminal': self.is_terminal,
            'reward': self.reward,
            'em': self.em,
        }


def node_trajectory_to_text(node_string):
    """将 ``str(Node)`` 格式的多行字符串解析为 Thought/Action/Observation 文本。

    专用于 ``get_unique_trajectories``：把失败轨迹的节点摘要还原成
    LLM 可读的标准格式（``Thought {depth}: ...`` 等）。

    参数:
        node_string: ``collect_trajectory`` 返回的拼接字符串。

    返回:
        str: 格式化后的轨迹文本，仅保留 depth > 0 的节点。
    """
    lines = node_string.split('\n')
    formatted_lines = []
    for line in lines:
        try:
            depth = int(line.split(",")[0].split("=")[1].strip())
            thought = line.split(", thought=")[1].split(", action=")[0].strip()
            action = line.split(", action=")[1].split(", observation=")[0].strip()
            observation = line.split(", observation=")[1].split(")")[0].strip()
        except IndexError:
            continue

        if depth != 0:
            if thought:
                formatted_lines.append(f"Thought {depth}: {thought}")
            if action:
                formatted_lines.append(f"Action {depth}: {action}")
            if observation:
                formatted_lines.append(f"Observation {depth}: {observation}")

    return '\n'.join(formatted_lines)


def collect_all_nodes(node):
    """从给定节点开始递归收集所有节点。"""
    nodes = [node]
    for child in node.children:
        nodes.extend(collect_all_nodes(child))
    return nodes


def collect_trajectory(node):
    """从当前节点回溯到根节点，收集路径上所有节点的摘要字符串。

    参数:
        node: 当前节点（通常是一个 terminal 节点）。

    返回:
        str: 按时间顺序拼接的 ``str(Node)`` 多行文本。
    """
    trajectory = []
    while node:
        trajectory.append(str(node))
        node = node.parent
    return '\n'.join(reversed(trajectory))
