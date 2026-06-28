"""MCTS 树操作。

本模块只处理节点选择、终止节点估值和 rollout 结果回传，不直接调用
LLM、prompt 或环境工具。
"""

import logging


def select_node(node):
    """按 UCT 从搜索树中选出一个可继续扩展的节点。

    若当前分支下已存在 ``reward == 1`` 的 terminal child，直接返回该
    成功节点。没有可探索 child 时，将当前死胡同从父节点中移除并回溯。
    """
    while node and node.children:
        logging.info(f"Selecting from {len(node.children)} children at depth {node.depth}.")
        terminal_children = [child for child in node.children if child.is_terminal]

        node_with_reward_1 = next((child for child in terminal_children if child.reward == 1), None)
        if node_with_reward_1:
            logging.info(f"Found terminal node with reward 1 at depth {node.depth}.")
            return node_with_reward_1

        explorable_children = [
            child for child in node.children
            if not child.is_terminal and not child.is_subtask_terminal
        ]
        if not explorable_children:
            logging.info(f"No explorable children at depth {node.depth}. Backtracking...")
            parent = node.parent
            if parent and node in parent.children:
                parent.children.remove(node)
            node = parent
            continue

        node = max(explorable_children, key=lambda child: child.uct(), default=None)
        if node is None:
            return None
        logging.info(f"Selected node at depth {node.depth} with UCT {node.uct()}.")

    return node


def _terminal_child_value(child):
    if child.reward not in (None, 0):
        return child.reward
    if child.is_terminal:
        return -0.1
    if child.is_subtask_terminal:
        return child.reward if child.reward not in (None, 0) else 0.1
    return 0.1


def backpropagate(node, value):
    """将 rollout 结果从叶节点回传到根节点。

    ``value`` 是 rollout 返回的路径估值。普通祖先节点使用该值更新
    平均 value；``reward == 0`` 的 terminal 节点额外施加负惩罚；
    ``is_subtask_terminal`` 节点会被压低，避免继续沿已完成子任务扩展。

    参数:
        node: rollout 结束时所在的叶节点。
        value: rollout 得到的路径估值。
    """
    while node:
        node.visits += 1

        if node.is_terminal:
            if node.reward == 0:
                node.value = (node.value * (node.visits) + (-1)) / (node.visits + 1)
                logging.info(f"Backpropagating with reward 0 at depth {node.depth}. New value: {node.value}.")
            else:
                node.value = (node.value * (node.visits) + value) / (node.visits + 1)
                logging.info(f"Backpropagating with non-zero reward at depth {node.depth}. New value: {node.value}.")
        elif node.is_subtask_terminal:
            node.value = -10

            if node.parent.parent:
                node.parent.is_subtask_terminal = True
        else:
            node.value = (node.value * (node.visits) + value) / (node.visits + 1)
            logging.info(f"Backpropagating at depth {node.depth}. New value: {node.value}.")

        node = node.parent
