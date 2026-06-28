import json
import base64
import logging
import os
import numpy as np
from functools import partial
import copy

from t2agent.tasks.mmfake.prompts import evaluate_prompt
from t2agent.models.openai_client import gpt
from t2agent.utils.scoring import value_outputs_unwrap
from t2agent.tasks.mmfake.decision import extract_max_reward_item

# 入口（下方 lats_search）一次性调用 set_llm() 配置 client；所有调用方——
# 包括另一个模块的 detenv.vqa_step——通过本文件的 `llm` 拿同一份 client。
from t2agent.models.registry import llm, set_llm

# Node + 节点 walker 已迁到 t2agent.search.node；本文件直接使用包内实现。
from t2agent.search.node import (
    Node,
    node_trajectory_to_text,
    collect_all_nodes,
    collect_trajectory,
)

# 纯 MCTS 阶段函数已迁到 t2agent.search.mcts。LLM 耦合的阶段
# （evaluate_node / expand_node / rollout / generate_new_states*）暂时
# 留在下方本文件里——等 LLM dependency injection 完成后再继续拆。
from t2agent.search.mcts import (
    select_node,
    _terminal_child_value,
    backpropagate,
)

global reflection_map
global failed_trajectories
reflection_map = []
failed_trajectories = []

ROLE_NAMES = ("actor", "judge", "vqa", "reflection")


def _configure_role_llms(args):
    """按角色配置 LLM client。

    默认行为：如果 args 里没有指定 role 专属 backend，则所有角色共用
    args.backend。支持通过 ``args.actor_backend``、``args.judge_backend``
    等字段为不同搜索阶段分配不同模型（例如 actor 用轻量模型，
    judge 用强模型）。配置结果写入进程级 registry，后续 ``llm()``
    调用会根据 role 自动路由到对应 client。
    """
    default_api_base = os.getenv("OPENAI_API_BASE", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    default_key_env = getattr(args, "api_key_env", "OPENAI_API_KEY")
    configured = {}
    for role in ROLE_NAMES:
        backend = getattr(args, f"{role}_backend", None) or getattr(args, "backend")
        api_base = (
            getattr(args, f"{role}_api_base", None)
            or getattr(args, "api_base", None)
            or default_api_base
        )
        key_env = getattr(args, f"{role}_api_key_env", None) or default_key_env
        api_key = os.getenv(key_env, "")
        set_llm(
            partial(
                gpt,
                model_name=backend,
                temperature=getattr(args, "temperature", 1.0),
                api_key=api_key,
                api_base=api_base,
            ),
            role=role,
        )
        configured[role] = {"backend": backend, "api_base": api_base, "api_key_env": key_env}
    logging.info("configured_role_llms=%s", configured)




def get_value(task, node, y, n_evaluate_sample, cache_value=True):
    """调用 LLM judge 对单条候选轨迹打分（1-10）。

    流程：
      1. 用 ``task.value_prompt_wrap`` 组装评估 prompt；
      2. 若 cache 命中则直接返回；
      3. 否则调用 judge role 的 LLM，再用 ``value_outputs_unwrap``
         从自由文本中解析出整数分数；
      4. 结果写回 ``task.value_cache`` 供后续复用。

    参数:
        task: TaskPrompt 实例，负责 prompt 组装与缓存。
        node: 当前评估的节点，用于取 question / image_tensor 等。
        y: 候选轨迹文本（通常来自 ``generate_prompt``）。
        n_evaluate_sample: 采样次数（当前实现取 n=1 即可）。
        cache_value: 是否启用 value_cache。

    返回:
        int: 1-10 的 correctness score。
    """
    global reflection_map
    global failed_trajectories

    unique_trajectories = get_unique_trajectories(failed_trajectories)
    value_prompt = task.value_prompt_wrap(node.question, y, unique_trajectories, reflection_map, node)
    logging.info(f"Current: {node.question}")
    logging.info(f"Current: {y}")
    if cache_value and value_prompt in task.value_cache:
        return task.value_cache[value_prompt]
    logging.info(f"VALUE PROMPT: {value_prompt}")
    value_outputs = llm(value_prompt,
                        role="judge",
                        n=n_evaluate_sample)
    logging.info(f"VALUE OUTPUTS: {value_outputs}")
    value = value_outputs_unwrap(value_outputs[0])
    logging.info(f"VALUES: {value}")
    if cache_value:
        task.value_cache[value_prompt] = value
    return value



def get_values(task, node, ys, n_evaluate_sample, cache_value=True):
    """批量评估多条候选轨迹，去重避免同一条轨迹重复调用 LLM。

    参数:
        ys: 候选轨迹文本列表。
        其余参数同 ``get_value``。

    返回:
        list[int]: 与 ys 一一对应的分数列表。
    """
    values = []
    local_value_cache = {}
    for y in ys:  # each partial output
        if y in local_value_cache:  # avoid duplicate candidates
            value = 0
        else:
            value = get_value(task, node, y, n_evaluate_sample, cache_value=cache_value)
            local_value_cache[y] = value
        values.append(value)
    return values

def validate_action(action):
    """校验 LLM 输出的动作是否符合合法动作空间。

    合法动作类型：
      - 工具动作：Wikipedia / Google / Detect / VQA / Entity / Time
      - 终止动作：Finish[TEXT REFUTE] / Finish[IMAGE REFUTE] /
        Finish[MISMATCH] / Finish[ORIGINAL] / Finish[TEXT SUPPORT] /
        Finish[IMAGE SUPPORT] / Finish[MATCH]

    返回:
        bool: True 表示合法，False 表示非法。
    """
    act=action.split("[")[0].lower()
    if act in ["wikipedia","google","detect","vqa","entity","time"]:
        return True
    if act =="finish":
        if action in ["Finish[TEXT REFUTE]","Finish[IMAGE REFUTE]","Finish[MISMATCH]","Finish[ORIGINAL]","Finish[TEXT SUPPORT]","Finish[IMAGE SUPPORT]","Finish[MATCH]"]:
            return True
    print("warning!===========================")
    logging.info(f"Invalid action: {action}")
    return False

def get_samples(task, x, y, n_generate_sample, prompt_sample, node):
    """根据当前节点状态生成 LLM 候选动作（Thought + Action）。

    流程：
      1. 若失败轨迹积累到一定数量，触发 ``generate_self_reflection``
         生成反思提示；
      2. 按 ``prompt_sample``（standard / cot）选择 prompt 模板；
      3. 调用 actor role 的 LLM 生成候选样本；
      4. 对样本做后处理：补全缺失前缀、拆分 Thought/Action、
         过滤非法动作，最多重试 3 次直到拿到有效结果。

    特殊处理（image 子任务硬编码兜底）：
      - 若 observation 已明确说明图片符合事实，直接返回
        ``Finish[IMAGE SUPPORT]``；
      - 若 observation 已明确说明图片违背事实，直接返回
        ``Finish[IMAGE REFUTE]``。
      这避免了 LLM 在确定性场景下仍做无意义采样。

    参数:
        x: 当前轨迹文本（来自 ``generate_prompt``）。
        y: 当前已生成的部分输出，通常作为 Thought 前缀。
        n_generate_sample: 采样数量。
        prompt_sample: prompt 模板策略（standard / cot）。
        node: 当前节点，用于取 image_tensor / sub_task 等。

    返回:
        list[str]: 格式化后的 Thought + Action 字符串列表。
    """
    global failed_trajectories
    global reflection_map
    unique_trajectories = get_unique_trajectories(failed_trajectories)
    if len(unique_trajectories) > len(reflection_map) and len(unique_trajectories) < 4:
        print("generating reflections")
        reflection_map = task.generate_self_reflection(unique_trajectories, x, node)
    if prompt_sample == 'standard':
        prompt = task.standard_prompt_wrap(x, y, node)
    elif prompt_sample == 'cot':
        prompt = task.cot_prompt_wrap(x, y, reflection_map, node)
    else:
        raise ValueError(f'prompt_sample {prompt_sample} not recognized')
    logging.info(f"PROMPT: {prompt}")
    out_list = []
    count=0
    while out_list==[] and count<3:
        count = count + 1
        if node.sub_task == "image" and "the news image conforms to the objective facts." in x.lower():
            samples = [
                "According to the observation, the news image conforms to the objective facts.\nAction: Finish[IMAGE SUPPORT]"]
        elif node.sub_task == "image" and "the news image goes againts the objective facts." in x.lower():
            samples = [
                "According to the observation, the news image goes againts the objective facts.\nAction: Finish[IMAGE REFUTE]"]
        else:
            if node.sub_task=="text":
                samples = llm(prompt,
                              role="actor",
                              n=n_generate_sample,temperature=(1/count))  # 这里似乎不需要image信息, image_tensor=node.image_tensor,image_size=node.image_size)
            else:
                samples = llm(prompt,
                              role="actor",
                              n=n_generate_sample, image_tensor=node.image_tensor,image_size=node.image_size,temperature=(1/count)) # 有图片的时候直接就输入图片
        out_list = []

        for sample in samples:
            if not y.lower() in sample.lower() and not sample.lower().startswith(
                    "action") and not sample.lower().startswith(
                    "thought"):
                sample = y + sample
            sample = sample.replace("\n\n", "\n")
            item_list = sample.split("\n")
            thought_action = ""
            if len(item_list) == 1:  # 如果只有一个东西，那么thougth和action都是他
                if "[" in item_list[0] and "]" in item_list[0] and ": " in item_list[0] and validate_action(item_list[0].split(": ")[1]):
                    thought_action = "Thought : " + item_list[0].split(": ")[1] + "\nAction : " + \
                                     item_list[0].split(": ")[1]
                    out_list.append(thought_action)
                continue
            if len(item_list) == 2:
                if "thought" not in item_list[0].lower():
                    thought = y + item_list[0]
                else:
                    thought = item_list[0]
                if "action" not in item_list[1].lower():
                    action="Action : "+item_list[1]
                else:
                    action=item_list[1]
                if "[" in action and "]" in action and ": " in action and "]" in action and validate_action(
                        action.split(": ")[1].split("]")[0] + "]"):
                    out_list.append(thought + "\n" + action)
                continue
            for item in item_list:
                if item.lower().startswith(y.lower()):
                    thought_action = item
                if item.lower().startswith("action") and thought_action != "" and ": " in item and "]" in item and validate_action(
                        item.split(": ")[1].split("]")[0] + "]"):
                    thought_action = thought_action + "\n" + item
                    out_list.append(thought_action)
                    break  # 找到之后就跳出内循环，然后去看下一个sample

        print("samples=======:\n", samples)
        print("outlist=======:\n", out_list)
        logging.info(f"SAMPLES: {samples}")
        logging.info(f"OUTLIST: {out_list}")
    return out_list


def get_unique_trajectories(failed_trajectories, num=5):
    """从失败轨迹中按 ``final_answer`` 去重，取前 num 条。

    作用：避免反思阶段输入大量同质失败轨迹，减少 token 浪费。

    参数:
        failed_trajectories: 每条记录含 ``final_answer`` 和 ``trajectory``。
        num: 最大返回条数。

    返回:
        list[str]: 去重后的轨迹文本列表（已调用 ``node_trajectory_to_text``
        格式化为可读形式）。
    """
    unique_trajectories = []
    seen_final_answers = set()
    for traj in failed_trajectories:
        final_answer = traj.get('final_answer')
        if final_answer not in seen_final_answers:
            unique_trajectories.append(node_trajectory_to_text(traj['trajectory']))
            seen_final_answers.add(final_answer)
        if len(unique_trajectories) >= num:
            break
    return unique_trajectories


def get_exist():
    """获取已处理样本的 image_path 集合（用于增量续跑过滤）。

    当前实现返回空列表（原逻辑已注释掉）。如需启用续跑，
    可取消注释并指向已有的稳定 answer 文件，自动跳过已跑过的样本。
    """
    exist_path = []
    # with open('log_logs_fakebench_val4.1-nano/fakebench_valgpt-4.1-nano2025-10-15-22combine_clear.json', 'r', encoding='utf-8') as f:
    #     data_list = json.load(f)  # 加载 JSON 数据，假设每个文件中是一个列表
    #     for item in data_list:
    #         image_path = item.get("image_path")
    #         exist_path.append(image_path)
    return exist_path



def lats_search(args, task, env, idx=0, iterations=30):
    """
    基于语言模型增强的蒙特卡洛树搜索主函数
    核心功能：通过多轮迭代探索问题解空间，寻找最优答案路径

    参数：
    iterations: 最大迭代次数（控制计算资源）
    # idx: 问题在数据集中的索引
    返回：最佳节点及其评估指标
    """
    # `llm` is now imported from t2agent.models.registry; configure it once below.
    global failed_trajectories
    global reflection_map


    # 环境初始化（并加载指定问题）
    text, fake_cls, gt_answers, image_path = env.reset(idx=idx)  # 应该在x这里同时获取文本和图片的信息
    exist_path = get_exist()
    if image_path in exist_path:
        print("exist: ", image_path)
        logging.warning("sample already exists in stable answers; returning neutral result.")
        answer_dict = {'image_text': text, 'image_path': image_path, 'gt_answers': gt_answers,
                       'multiple_gt_answers': fake_cls, "trajectory": []}
        return {"action": "finish[original]"}, 0, [], 0, 0, answer_dict

    text = f'''News Text: {text}\n'''
    print(text, image_path)

    answer_dict = {'image_text': text, 'image_path': image_path,  'gt_answers': gt_answers,
                   'multiple_gt_answers': fake_cls, "trajectory": []}


    # 模型初始化
    # if "gpt" in args.backend:
    # 初始化语言模型配置（固定temperature确保结果稳定性）
    _configure_role_llms(args)
    with open(image_path, "rb") as image_file:
        image_tensor = base64.b64encode(image_file.read()).decode('utf-8')
        image_size = None


    # 搜索树初始化（创建根节点）
    root = Node(state=None, question=text, image_path=image_path, image_tensor=image_tensor, image_size=image_size)


    all_nodes = []  # 全节点追踪（用于调试）
    failed_trajectories = []  # 失败轨迹记录
    terminal_nodes = []  # 终止节点池
    reflection_map = []  # 反思提示缓存
    logging.basicConfig(filename=args.log, level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s',
                        filemode='a')


    # 主搜索循环
    for i in range(iterations):

        logging.info(f"Iteration {i + 1}...")

        # 判断是否子任务全部核查完成，最终结果判断为真实 （剪枝）
        sub_task_terminal = 0

        for child in root.children:
            if not child.is_subtask_terminal:
                break
            else:
                sub_task_terminal = sub_task_terminal + 1
        if sub_task_terminal == 3:  # 设置最大行动步骤 （三个子任务都确认是真且置信度高）
            root.state["action"] = "Finish[ORIGINAL]"
            root.state["observation"] = "FINISH[IMAGE SUPPORTS],FINISH[TEXT SUPPORTS],FINISH[MATCH]"
            return root.state, root.value, all_nodes, root.reward, root.em, answer_dict

        # 阶段1：节点选择
        node = select_node(root)
        if node is None:
            logging.info(f"No explorable node remains at iteration {i + 1}. Ending search.")
            break


        # 记录
        answer_dict["trajectory"].append(f"===================iteration {i}=========================")
        answer_dict["trajectory"].append(f"===================select node=========================")
        # 字符串列表：该节点到根节点路径上所有节点的状态(thought、action、observation), 如果是根节点, 则返回空列表
        node_state = generate_state(node)   
        answer_dict["trajectory"] = answer_dict["trajectory"] + node_state

        # 处理无效节点（死胡同回溯）# 动态剪枝无效分支
        while node is None or (node.is_terminal and node.reward != 1):  # 如果是true就把node is terminal设置成1就行了
            logging.info(f"Need to backtrack or terminal node with reward 0 found at iteration {i + 1}, reselecting...")
            node = select_node(root)  # 重新选择
            if node is None:
                logging.info(f"No explorable node remains after reselect at iteration {i + 1}.")
                break

        # 终止条件检查
        if node is None:
            logging.info("All paths lead to terminal nodes with reward 0. Ending search.")
            break
        if node.is_terminal and node.reward == 1:
            logging.info(f"Terminal node with reward 1 found at iteration {i + 1}")
            return node.state, node.value, all_nodes, node.reward, node.em, answer_dict

        # 阶段2：节点扩展
        # 如果是从根节点的第一次扩展，则创建text, image, match三个子节点，也就是创建检查这三个中错误类型真实性的子任务
        expand_node(node, args, task, env, i)
        if node.children:
            node.children[0].show()


        # 处理扩展失败（深度限制或无效生成）
        while node.is_terminal or not node.children:
            logging.info(f"Depth limit node found at iteration {i + 1}, reselecting...")
            node = select_node(root)
            if node is None:
                logging.info(f"No explorable node remains while handling expansion failure at iteration {i + 1}.")
                break
            expand_node(node, args, task,env, i)

        if node is None:
            break

        # 阶段3：价值评估
        evaluate_node(node, args, task, i)  # 新expand的子节点，用gpt评估对应节点的value（范围0-1）
        # 记录
        answer_dict["trajectory"].append(f"===================expand node=========================")
        node_state = get_expended_node(node)
        answer_dict["trajectory"] = answer_dict["trajectory"] + node_state

        # 阶段4：模拟走子
        reward, terminal_node, roll_out_state = rollout(max(node.children, key=lambda child: child.value), args, task,env,
                                                        max_depth=args.depth)
        terminal_nodes.append(terminal_node)
        answer_dict["trajectory"].append(f"===================rollout=========================")
        answer_dict["trajectory"] = answer_dict["trajectory"] + [roll_out_state]

        # 成功路径快速返回
        if terminal_node.reward == 1:
            logging.info("SUCCESSFUL TRAJECTORY FOUND DURING SIMULATION")
            return terminal_node.state, terminal_node.value, [], terminal_node.reward, terminal_node.em, answer_dict

        # 阶段5：价值回溯
        backpropagate(terminal_node, reward)  # 这里价值回溯好像没有起到应有的作用~
        all_nodes_list = collect_all_nodes(root)
        all_nodes = [(node, node.value) for node in all_nodes_list]

        # 二次成功路径检查
        terminal_nodes_with_reward_1 = [node for node in all_nodes_list if
                                        node.is_terminal and node.reward == 1]
        if terminal_nodes_with_reward_1:
            logging.info(f"Terminal node with reward 1 found at iteration {i + 1}")
            best_node = max(terminal_nodes_with_reward_1, key=lambda x: x.value)
            return best_node.state, best_node.value, all_nodes, best_node.reward, best_node.em, answer_dict

        for j, (node, value) in enumerate(all_nodes):
            logging.info(f"Node {j + 1}: {str(node)}")

        logging.info(f"State of all_nodes after iteration {i + 1}: {all_nodes}")

    # 最终结果提取
    all_nodes_list = collect_all_nodes(root)
    all_nodes_list.extend(terminal_nodes)

    # 最后不是选择最大的，而是分析all_node_list中的结果，然后综合给出最后的判断
    final_dist={}
    for node in all_nodes_list:
        if node.sub_task!=None and "finish" in node.state['action'].lower():
            if node.sub_task not in final_dist.keys():
                final_dist[node.sub_task]=[node]
            else:
                final_dist[node.sub_task].append(node)

    best_final_dist={}
    out_dict={}
    for sub_task in final_dist.keys():
        best_child_curr = max(final_dist[sub_task], key=lambda x: x.reward)
        best_final_dist[sub_task]=best_child_curr
        out_dict[best_child_curr.state["action"]]=(best_child_curr.is_subtask_terminal,best_child_curr.value,best_child_curr.reward)

    predict = extract_max_reward_item(out_dict)
    return {"action":predict},root.value,all_nodes,root.reward,root.em,answer_dict

def expand_node(node, args, task, env, depth):
    """节点扩展：为当前节点生成子节点。

    若当前深度已达 ``args.depth`` 限制，直接将节点标记为 terminal。
    否则：
      - 深度为 0（根节点）时调用 ``generate_new_states0``，一次性创建
        text / image / match 三个子任务节点；
      - 深度 > 0 时调用 ``generate_new_states``，由 LLM 自主生成候选动作。

    参数:
        node: 待扩展的父节点。
        args: CLI / 运行参数，含 depth 限制与采样数。
        task: TaskPrompt 实例，用于 prompt 组装。
        env: DetEnv / Wrapper，用于执行动作并获取 observation。
        depth: 当前迭代深度（仅用于区分根扩展 vs 常规扩展）。
    """
    if node.depth >= args.depth:
        logging.info("Depth limit reached")
        print("Depth limit reached")
        node.is_terminal = True
        return
    if depth == 0:  # 从根节点的第一次扩展
        new_nodes = generate_new_states0(node, args, task, env,args.n_generate_sample)  # 扩展新的节点，只有经过rollout的节点才是被探索过的
    else:
        new_nodes = generate_new_states(node, args, task, env,args.n_generate_sample)  # 扩展新的节点，只有经过rollout的节点才是被探索过的
    node.children.extend(new_nodes)


def rollout(node, args, task,env, max_depth=6):
    """
    蒙特卡洛树搜索的模拟阶段（快速走子）
    功能：从当前节点快速展开，评估路径价值

    参数：
    node: 当前决策节点
    max_depth: 最大模拟深度（防止无限循环）
    """
    logging.info("ROLLING OUT")
    depth = node.depth
    n = 2
    rewards = [0]
    # info={"answer":None}
    # 模拟循环：直到终止节点或达到深度限制 或者找到了答案
    while not node.is_terminal and not node.is_subtask_terminal and depth < max_depth:# and info["answer"] is None:
        # 生成候选子节点（rollout 阶段）
        logging.info(f"ROLLING OUT {depth}")
        new_states = []
        values = []

        # 生成候选子节点（带重试机制）# 确保至少生成一个有效状态
        count = 0
        while len(new_states) == 0 and count < 2:
            new_states = generate_new_states(node, args, task,env, n)
            count = count + 1
        if len(new_states)==0: #如果生成了很多次还是没有得到有效的结果，
            logging.warning("operation failed; returning low reward instead of aborting.")
            return 0, node, generate_state(node)
        # 价值评估阶段 把新生成的节点和历史路径都拼接到一起，用于后续输入llm评估整个的价值

        for state in new_states:

            if state.is_terminal and state.reward==1:  # 发现正确的终止节点，立即返回。如果是不确定的终止节点，那需要计算一下得分再继续
                logging.info("ROLLOUT FINISHED")
                return state.reward, state, generate_state(state)  # 立即返回该节点

        child_prompts = [generate_prompt(child) for child in new_states if  child is not None] #not child.is_terminal and
        # 获取GPT对候选路径的价值评估（带重试）
        count = 0
        while len(values) == 0 and count < 2:  # 确保获得有效评估
            values = get_values(task, node, child_prompts, args.n_evaluate_sample)  # 用gpt打了个分
            count=count+1
        if count >= 2:
            logging.warning("rollout failed to obtain values; using fallback values.")
            values = [
                state.reward if state.is_terminal or state.is_subtask_terminal else 0.1
                for state in new_states
            ]

        # 选择价值最高的子节点继续展开
        max_value_index = values.index(max(values))
        node = new_states[max_value_index]
        rewards.append(max(values))  # 记录当前步骤价值
        depth += 1  # 更新深度

        # 深度限制处理（视为失败路径）
        if node.reward != 0:
            return 0.5 * sum(rewards) / len(rewards) + 0.5 * node.reward, node, generate_state(node)
        if depth == max_depth and node.reward == 0:
            rewards = [-1]  # 重置奖励为惩罚值，如果达到了最终的深度，但是还没有生成有效的answer那这个路径就是很差的，需要有个惩罚
    logging.info("ROLLOUT FINISHED")
    # 返回平均奖励和最终节点（用于回溯）
    return 0.5 * sum(rewards) / len(rewards) + 0.5 * node.reward, node, generate_state(node)


def _parse_thought_action(action_text: str, depth: int = None):
    """从 LLM 输出的动作文本中解析 Thought 和 Action 行。

    Args:
        action_text: 原始动作文本，含 Thought/Action 行。
        depth: 若指定，只匹配 ``Thought {depth}``；否则匹配任意 ``Thought``。

    Returns:
        (thought_line, action_line) 元组；找不到时返回 ("", None)。
    """
    prefix = f"Thought {depth}" if depth is not None else "Thought"
    thought_line = next(
        (line.split(":", 1)[1].strip() for line in action_text.split("\n")
         if line.startswith(prefix) and ":" in line),
        "",
    )
    action_line = next(
        (line.split(":", 1)[1].strip() for line in action_text.split("\n")
         if line.startswith("Action") and ":" in line),
        None,
    )
    return thought_line, action_line


def _parse_action_parts(action_line: str):
    """从 Action 行解析动作类型和参数。

    例如 ``Wikipedia[Cwm Cadnat]`` -> ``("Wikipedia", "Cwm Cadnat")``。
    """
    if not action_line:
        return "", ""
    action_type = action_line.split("[")[0] if "[" in action_line else action_line
    action_param = action_line.split("[")[1].split("]")[0] if "[" in action_line else ""
    return action_type, action_param


def generate_new_states0(node, args, task,env, n):
    """
    生成新的候选状态节点，驱动MCTS树的扩展

    参数:
    node: 当前待扩展的父节点
    n: 生成候选动作的数量
    返回: 去重后的新节点列表
    """
    global failed_trajectories  # 全局失败轨迹记录
    sampled_actions = [
        "Thought 0: There may be false content in the news text. I will verify the news text. The actions i can use in this subtask are Wikipedia[entity] and Finish[answer]. The results of this subtask should be Finish[TEXT REFUTE] or Finish[TEXT SUPPORT] \nAction 0: Think[text]",
        "Thought 0: The news image may be deepfake. I will verify the news image. The actions i can use in this subtask are Detect[image] and Finish[answer]. The results of this subtask should be Finish[IMAGE REFUTE] or Finish[IMAGE SUPPORT]\nAction 0: Think[image]",
        "Thought 0: The pictures and text of the news may not match. I will check whether the text and the image are match. The actions i can use in this subtask are VQA[question], Finish[answer]. The results of this subtask should be Finish[MATCH] or Finish[MISMATCH]\nAction 0: Think[match]"]
    logging.info(f"SAMPLED ACTION: {sampled_actions}")

    # # 基于思维-动作对的哈希去重
    unique_states = {}
    for action in sampled_actions:
        # 深度拷贝父节点状态（保持状态隔离）
        new_state = copy.deepcopy(node.state)

        thought_line, action_line = _parse_thought_action(action, depth=node.depth)
        unique_key = f"{thought_line}::{action_line}"
        action_type, action_param = _parse_action_parts(action_line)

        # 根据子任务类型设置不同 question 文本：
        # text 只看新闻文本；image 只看图片；match 同时给文本+图片
        if action_param == "text":
            new_node = Node(state=new_state, question=node.question.split("\n")[0], image_path=node.image_path,
                            image_tensor=node.image_tensor, image_size=node.image_size,
                            parent=node, sub_task=action_param)
        elif action_param == "image":
            new_node = Node(state=new_state, question="The news image is given to you",
                            image_path=node.image_path,
                            image_tensor=node.image_tensor, image_size=node.image_size,
                            parent=node, sub_task=action_param)
        else:
            new_node = Node(state=new_state,
                            question=node.question.split("\n")[0] + "\nThe news image is given to you",
                            image_path=node.image_path,
                            image_tensor=node.image_tensor,
                            image_size=node.image_size,
                            parent=node, sub_task=action_param)

        # 初始节点非终止，reward 和 value 由后续 evaluate_node 填充
        new_node.is_terminal = 0
        new_node.reward = 0
        new_node.depth = node.depth + 1
        unique_states[unique_key] = new_node
        logging.info(f"NEW NODE: {new_node}")
    return list(unique_states.values())



# 这个函数感觉是需要根据任务进行修改的
def generate_new_states(node, args, task, env,n):
    """
    生成新的候选状态节点，驱动MCTS树的扩展

    参数:
    node: 当前待扩展的父节点
    n: 生成候选动作的数量
    返回: 去重后的新节点列表
    """
    global failed_trajectories  # 全局失败轨迹记录
    image_path = node.image_path

    # 生成子节点往前的所有的prompt
    prompt = generate_prompt(node)
    # 调用语言模型生成候选动作（如GPT）
    sampled_actions = get_samples(task, prompt, f"Thought {node.depth}: ", n, prompt_sample=args.prompt_sample,
                                  node=node)
    logging.info(f"SAMPLED ACTION: {sampled_actions}")
    print(f"SAMPLED ACTION: {sampled_actions}")
    # 调试用，记录尝试过的动作
    tried_actions = []
    # 基于思维-动作对的哈希去重
    unique_states = {}
    for action in sampled_actions:
        # 深度拷贝父节点状态（保持状态隔离）
        new_state = copy.deepcopy(node.state)

        thought_line, action_line = _parse_thought_action(action)

        # fallback：image 子任务若 LLM 只输出 Thought 没给 Action，
        # 默认执行 Detect[image] 做图像真实性检测
        if action_line is None:
            if "finish[" not in thought_line.lower() and node.sub_task == "image":
                action_line = "Detect[image]"
            else:
                # 其余情况直接把 Thought 内容当 Action（如 Finish[TEXT SUPPORT]）
                action_line = thought_line

        unique_key = f"{thought_line}::{action_line}"
        if unique_key in unique_states:
            continue

        tried_actions.append(action_line)

        if action_line:
            action_type, action_param = _parse_action_parts(action_line)

            # 环境交互（带自动重试机制）
            actions = [f"{action_type.lower()}[{action_param}]", "Thought: " + thought_line, "Action: " + action_line]

            obs, r, done, info = env.step(actions, node)


            # 构建新节点状态，在当前节点下的思考和行动
            # 更新新节点状态字典
            new_state['thought'] = thought_line
            new_state['action'] = action_line
            new_state['observation'] = obs

            # 创建节点并设置属性  # 继承原始问题 # 设置父指针
            new_node = Node(state=new_state, question=node.question, image_path=node.image_path,
                            image_tensor=node.image_tensor, image_size=node.image_size, parent=node,
                            sub_task=node.sub_task)  # 这里新建了new node，默认的value是0
            new_node.is_terminal = r == 1 or done  # 终止条件：成功或环境终止
            new_node.is_subtask_terminal = r == -1
            new_node.reward = r
            new_node.depth = node.depth + 1
            if r == 1:  # 成功时记录精确匹配指标（本项目使用场景有限）
                new_node.em = info.get('em')
            unique_states[unique_key] = new_node
            logging.info(f"NEW NODE: {new_node}")
            logging.info(f"Feedback: {info}")

            # 失败轨迹记录（用于后续反思）
            if new_node.is_terminal and r == 0:  # r=0 无返回，r=1 正确，r=-1 错误，其余为置信度
                trajectory = collect_trajectory(new_node)
                failed_trajectories.append(
                    {'trajectory': trajectory, 'final_answer': f"{action_type.lower()}[{action_param}]"})

    return list(unique_states.values())



def extract_list_from_string(input_string):
    """
    从字符串中提取形如 [0.4,0.5,0.1] 的列表并返回为 Python 列表。

    参数:
        input_string (str): 输入的字符串。

    返回:
        list: 提取出的浮点数列表。
    """

    match = input_string.split('[')[1].split(']')[0] if '[' in input_string and ']' in input_string else None

    if match:
        # 按逗号分隔字符串
        string_numbers = match.replace(" ", "").split(',')
        # 将分割后的字符串转换为浮点数
        try:
            numbers_list = [float(num.strip()) for num in string_numbers]
            return numbers_list
        except ValueError:
            print("转换为浮点数时出错，请检查输入格式。")
            return []
    else:
        print("未找到匹配的列表，请检查输入字符串。")
        return []


def evaluate_node(node, args, task, depth=-1):
    """
    评估新扩出的 children，同时保持 child 与 value 一一对齐。
    Terminal children 不送 value model 评分，它们复用 reward 推出的 value。
    """
    if not node.children:
        logging.warning("evaluate_node called with no children.")
        return 0

    if depth == 0:
        votes = [0, 0, 0]
        count = 0
        while sum(votes) == 0 and count < 3:
            value_outputs = llm(
                evaluate_prompt + node.question,
                role="judge",
                n=2,
                image_tensor=node.image_tensor,
                image_size=node.image_size,
                max_tokens=1000,
            )
            count += 1
            for value_output in value_outputs:
                value_list = extract_list_from_string(value_output)
                if len(value_list) == 3:
                    for i in range(3):
                        votes[i] += value_list[i]
                else:
                    print("fail calculate score, continue")
        if max(votes) > 0:
            votes = [round(x / max(votes), 2) for x in votes]
        else:
            logging.warning("root evaluate_node failed to parse votes; using uniform fallback.")
            votes = [1 for _ in node.children]
        if len(votes) < len(node.children):
            votes.extend([0.1] * (len(node.children) - len(votes)))
        votes = votes[:len(node.children)]
    else:
        non_terminal_children = [child for child in node.children if not child.is_terminal]
        non_terminal_prompts = [generate_prompt(child) for child in non_terminal_children]
        non_terminal_votes = []
        tcount = 0
        while not non_terminal_votes and non_terminal_prompts and tcount < 3:
            tcount += 1
            non_terminal_votes = get_values(task, node, non_terminal_prompts, args.n_evaluate_sample)
            logging.info(f"Length of votes: {len(non_terminal_votes)}")
            logging.info(f"Length of node.children: {len(node.children)}")
        if len(non_terminal_votes) < len(non_terminal_children):
            logging.warning("evaluate_node value model returned too few votes; padding fallback values.")
            non_terminal_votes.extend([0.1] * (len(non_terminal_children) - len(non_terminal_votes)))

        value_by_child_id = {
            id(child): non_terminal_votes[i]
            for i, child in enumerate(non_terminal_children)
        }
        votes = []
        for child in node.children:
            if child.is_terminal:
                votes.append(_terminal_child_value(child))
            else:
                votes.append(value_by_child_id.get(id(child), 0.1))

    if not votes:
        logging.warning("evaluate_node produced no votes.")
        return 0
    if max(votes) == 0:
        logging.warning("evaluate_node produced all-zero votes; applying fallback values.")
        votes = [
            _terminal_child_value(child) if child.is_terminal else 0.1
            for child in node.children
        ]

    for i, child in enumerate(node.children):
        child.value = votes[i] if i < len(votes) else 0.1
    return sum(votes) / len(votes)


def print_tree(node, level=0):
    """递归打印搜索树结构（调试用）。

    参数:
        node: 当前打印节点。
        level: 当前缩进层级。
    """
    indent = "  " * level
    print(f"{indent}{node}")
    for child in node.children:
        print_tree(child, level + 1)


def generate_prompt(node):
    """生成从根节点到当前节点的完整轨迹 prompt。

    遍历 parent 链，把每个节点的 Thought、Action、Observation 按
    时间顺序拼接成一段完整上下文，用于：
      - ``get_samples`` 中作为 actor 的输入；
      - ``get_values`` 中作为 judge 的评估对象。

    注意：根节点（parent 为 None）不保留 observation，避免重复输入
    原始 question。

    参数:
        node: 当前节点。

    返回:
        str: 包含 question + Thought/Action/Observation 链的完整 prompt。
    """
    trajectory = []
    question = node.question
    while node.parent:  # node 没有parent的时候不保存，对应的其实就是root节点
        new_segment = []
        if node.state['thought']:
            new_segment.append(f"Thought {node.depth - 1}: {node.state['thought']}")
        if node.state['action']:
            new_segment.append(f"Action {node.depth - 1}: {node.state['action']}")
        if node.state['observation'] and node.depth - 1 != 0:  # 根节点不保留 observation
            new_segment.append(f"Observation {node.depth - 1}: {node.state['observation']}")
        trajectory.append('\n'.join(new_segment))
        node = node.parent
    return question + '\n'.join(reversed(trajectory))


def generate_state(node):
    """生成从根节点到当前节点的结构化状态列表（用于日志记录）。

    与 ``generate_prompt`` 不同，本函数返回的是嵌套列表而非纯文本字符串，
    每个元素包含 Thought、Action、Observation、Value 四个字段，方便
    后续做可视化或轨迹分析。

    参数:
        node: 当前节点。

    返回:
        list[list[str]]: 按时间顺序排列的状态段列表。
    """
    trajectory = []
    while node.parent:  # node 没有parent的时候不保存，对应的其实就是root节点
        new_segment = []
        new_segment.append(f"Thought {node.depth - 1}: {node.state['thought']}")
        new_segment.append(f"Action {node.depth - 1}: {node.state['action']}")
        new_segment.append(f"Observation {node.depth - 1}: {node.state['observation']}")
        new_segment.append(f"Value: {node.value}")
        trajectory.append(new_segment)
        node = node.parent
    return trajectory[::-1]


def get_expended_node(node):
    """收集某节点下所有子节点的结构化状态（用于日志记录扩展结果）。

    参数:
        node: 已扩展的父节点。

    返回:
        list[list[str]]: 每个子节点的 Thought / Action / Observation /
        Value / Reward 状态段列表。
    """
    states = []
    for child in node.children:
        new_segment = []
        new_segment.append(f"Thought {child.depth - 1}: {child.state['thought']}")
        new_segment.append(f"Action {child.depth - 1}: {child.state['action']}")
        new_segment.append(f"Observation {child.depth - 1}: {child.state['observation']}")
        new_segment.append(f"Value: {child.value}")
        new_segment.append(f"Reward: {child.reward}")
        states.append(['\n'.join(new_segment)])
    return states
