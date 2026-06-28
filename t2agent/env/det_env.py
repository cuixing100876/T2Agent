import logging
import os
import re
import json
import time
import gym
import requests
from bs4 import BeautifulSoup
from googleapiclient.discovery import build
from urllib.parse import quote

from t2agent.tools import wikipedia as _wikipedia
from t2agent.tools import google as _google
from t2agent.tools import image as _image
from t2agent.tools.wikipedia import clean_str


class textSpace(gym.spaces.Space):
    """字符串动作空间（DetEnv 的所有 action 均为字符串指令）。"""
    def contains(self, x) -> bool:
        """判断 x 是否属于本 space。"""
        return isinstance(x, str)



class DetEnv(gym.Env):

    def __init__(self, args):
        """初始化检测环境。

        维护的状态：
          - page: 当前 Wikipedia 页面内容；
          - obs: 当前 observation（供 wrapper 读取）；
          - lookup_keyword / lookup_list / lookup_cnt: 段落查找相关；
          - steps: 当前步数；
          - search_time / num_searches: 统计搜索耗时；
          - mydict: 子任务完成时的标准化 observation 映射；
          - image_veracity / image_entity: 预加载的图片检测结果缓存。
        """
        super().__init__()
        self.page = None
        self.obs = None
        self.lookup_keyword = None
        self.lookup_list = None
        self.lookup_cnt = None
        self.steps = 0
        self.observation_space = self.action_space = textSpace()
        self.search_time = 0
        self.num_searches = 0
        self.mydict = {"text support": "the text veracity detection subtask is finished.",
                       "image support": "the image veracity detection subtask is finished",
                       "match": "the text-image consistency detection subtask is finished"}
        self.image_veracity = self.get_image_veracity(args.image_veracity)
        self.image_entity = self.get_image_entity(args.image_entity)

    def get_image_veracity(self, file_path):
        """加载图片真实性检测结果缓存（JSON）。"""
        return _image.load_image_veracity(file_path)

    def get_image_entity(self, file_path):
        """加载图片实体识别结果缓存（JSON）。"""
        return _image.load_image_entity(file_path)

    def _get_obs(self):
        return self.obs


    def reset(self, seed=None, return_info=False, options=None):
        """重置环境到初始状态"""
        self.obs = ("Interact with Wikipedia using search[], lookup[], and "
                    "finish[].\n")
        self.page = None
        self.lookup_keyword = None
        self.lookup_list = None
        self.lookup_cnt = None
        self.steps = 0
        observation = self._get_obs()
        return observation

    def remove_symbols(self, input_string):
        """去除查询字符串中的特殊符号，避免 Wikipedia / Google API 报错。"""
        return _wikipedia.remove_symbols(input_string)

    @staticmethod
    def get_page_obs(page):
        """将 Wikipedia 页面文本包装为 observation 格式。"""
        return _wikipedia.get_page_obs(page)

    @staticmethod
    def search_wiki(entity):
        """调用 Wikipedia API 搜索实体，返回 HTML 结果页。"""
        return _wikipedia.search_wiki(entity)

    def search_step(self, entity):
        """Wikipedia 搜索动作：将实体关键词转成可验证的事实片段。

        实现细节：
          1. 去除特殊符号；
          2. 尝试多轮变体查询（去括号、取前半段等），提高命中；
          3. 优先调用 Wikipedia REST Summary API 获取精炼摘要；
          4. 若 Summary 失败，回退到传统搜索 HTML 解析，提取前 5 条结果。

        参数:
            entity: 搜索关键词（如 "Barack Obama"）。

        返回:
            str: observation 文本（页面摘要或搜索结果列表）。
        """
        old_time = time.time()
        entity = self.remove_symbols(entity)

        def _wiki_search_titles(q, limit=3, timeout=8):
            try:
                r = requests.get(
                    "https://en.wikipedia.org/w/api.php",
                    params={
                        "action": "query",
                        "list": "search",
                        "srsearch": q,
                        "format": "json",
                        "srlimit": limit,
                    },
                    timeout=timeout,
                )
                data = r.json()
                items = (data.get("query") or {}).get("search") or []
                return [it.get("title") for it in items if isinstance(it, dict) and it.get("title")]
            except (requests.RequestException, json.JSONDecodeError, KeyError) as e:
                logging.warning("wiki_search_failed: %s", e)
                return []

        def _wiki_summary(title, timeout=8):
            try:
                r = requests.get(
                    f"https://en.wikipedia.org/api/rest_v1/page/summary/{quote(title)}",
                    timeout=timeout,
                    headers={"accept": "application/json"},
                )
                if r.status_code != 200:
                    return None
                data = r.json()
                txt = data.get("extract") or data.get("description")
                return txt
            except (requests.RequestException, json.JSONDecodeError, KeyError) as e:
                logging.warning("wiki_summary_failed: %s", e)
                return None

        candidates = []
        if entity:
            candidates.append(entity)
            if "(" in entity and ")" in entity:
                stripped = re.sub(r"\([^)]*\)", "", entity).strip()
                if stripped and stripped != entity:
                    candidates.append(stripped)
            parts = re.split(r"[–—\-|/]", entity)
            if parts and parts[0].strip() and parts[0].strip() != entity:
                candidates.append(parts[0].strip())
        seen = set()
        candidates = [c for c in candidates if not (c in seen or seen.add(c))]

        found = None
        suggestions = []
        for q in candidates:
            titles = _wiki_search_titles(q, limit=3)
            if titles:
                suggestions = titles
            for t in titles[:1]:
                summ = _wiki_summary(t)
                if summ:
                    found = summ
                    break
            if found:
                break

        if found:
            self.page = found
            self.obs = self.get_page_obs(found)
            self.lookup_keyword = self.lookup_list = self.lookup_cnt = None
            self.search_time += time.time() - old_time
            self.num_searches += 1
            logging.info("wiki_summary_obs=%s", self.obs)
            return self.obs

        response_text = self.search_wiki(entity)
        self.search_time += time.time() - old_time
        self.num_searches += 1
        soup = BeautifulSoup(response_text, features="html.parser")
        result_divs = soup.find_all("div", {"class": "mw-search-result-heading"})
        if result_divs:
            self.result_titles = [clean_str(div.get_text().strip()) for div in result_divs]
            self.obs = f"Could not find {entity}. Similar: {self.result_titles[:5]}."
        else:
            page = [p.get_text().strip() for p in soup.find_all("p") + soup.find_all("ul")]
            self.page = ""
            for p in page:
                if len(p.split(" ")) > 2:
                    self.page += clean_str(p)
                    if not p.endswith("\n"):
                        self.page += "\n"
            self.obs = self.get_page_obs(self.page)
            self.lookup_keyword = self.lookup_list = self.lookup_cnt = None
        logging.info("search_step_obs: %s", self.obs)
        return self.obs

    def google_search(self, query):
        """通过 ScrapingDog API 执行 Google 搜索，返回摘要与链接。

        参数:
            query: 搜索关键词。

        返回:
            tuple[str, list[str]]: (拼接后的标题+摘要文本, 链接列表)。
            若 API 异常或结果为空，返回 ("", [])。
        """
        claim = self.remove_symbols(query)
        num_results = 3

        api_key = os.getenv("SCRAPINGDOG_API_KEY", "").strip()
        if not claim or not api_key:
            return "", []

        max_retries = 6
        retry_delay = 1

        info=""
        links = []
        for attempt in range(max_retries):
            try:
                response = requests.get(
                    "https://api.scrapingdog.com/google/",
                    params={
                        "api_key": api_key,
                        "query": claim,
                        "results": str(num_results),
                        "country": "us",
                        "page": "0",
                    },
                    timeout=(8, 20),
                )
                if response.status_code != 200:
                    if attempt < max_retries - 1:
                        time.sleep(retry_delay)
                        retry_delay *= 1.5
                        continue
                    return "", []
                data = response.json()
                if isinstance(data, dict) and isinstance(data.get("message"), str) and "unauthorized" in data["message"].lower():
                    return "", []

                logging.info("google_query=%s", claim)
                items = []
                if isinstance(data, list):
                    items = data
                elif isinstance(data, dict):
                    for key in ("organic_results", "items", "results", "data"):
                        candidate = data.get(key)
                        if isinstance(candidate, list):
                            items = candidate
                            break
                if not items:
                    return "", []

                for i, item in enumerate(items):
                    if not isinstance(item, dict):
                        continue
                    title = item.get("title") or item.get("name") or "No title"
                    link = item.get("link") or item.get("url") or "No link"
                    snippet = item.get("snippet") or item.get("description") or ""
                    links.append(link)
                    info = info + title + " " + snippet + "\n" + link + "\n\n"
                return info, links

            except Exception as e:
                if attempt < max_retries - 1:
                    logging.warning("google_search_retry delay=%s error=%s", retry_delay, e)
                    time.sleep(retry_delay)
                    retry_delay *= 1.5
                else:
                    logging.warning("google_search_failed: %s", e)
                    return "", []

        return "", []

    def extract_text_from_url(self, url):
        """提取网页正文（委托给 ``t2agent.tools.google``）。"""
        return _google.extract_text_from_url(url)

    def find_relevant_text_by_similarity(self, text, query):
        """基于 LLM 从网页正文中提取与 query 语义最相关的段落。"""
        return _google.find_relevant_text_by_similarity(text, query)
    def google_step(self, entity, node):
        """Google 搜索 + 网页内容抓取动作。

        流程：
          1. 调用 ``google_search`` 获取搜索结果摘要与链接；
          2. 使用 Playwright 无头浏览器逐个打开链接，抓取正文；
          3. 对每个页面调用 ``find_relevant_text_by_similarity``，
             用 LLM 提取与 query 语义最相关的段落；
          4. 若找到相关内容即返回；否则回退到 Wikipedia 搜索。

        参数:
            entity: 搜索关键词。
            node: 当前节点（当前未使用，保留接口统一性）。

        返回:
            str: observation 文本（相关段落或失败提示）。
        """
        from playwright.sync_api import sync_playwright

        query=self.remove_symbols(entity)
        info,links = self.google_search(query)

        logging.info("google_links_found=%s", len(links))

        relevant_info = None
        obs=""
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()
            try:
                for link in links:
                    logging.info("fetching_link=%s", link)
                    text = self.extract_text_from_url(link, page=page)
                    if not text:
                        logging.info("empty_page_text link=%s", link)
                        continue

                    relevant_info = self.find_relevant_text_by_similarity(text, query)

                    if relevant_info!="":
                        logging.info("relevant_info_found source=%s", link)
                        obs=obs+relevant_info
                        break
            finally:
                browser.close()
        if not relevant_info:
            logging.info("no_relevant_info_found query=%s", query)

        if obs!="":
            return(obs)

        elif info!="":
            obs=self.search_step(entity)
            return obs
        else:
            obs="fail to find information, please search other key words or try wikipedia"
            logging.info("google_step_failed query=%s", query)
            return obs

    def _resolve_image_path(self, image_path, data_dict):
        """根据 image_path 在缓存字典中查找对应检测结果。"""
        return _image.resolve_image_path(image_path, data_dict)

    def detect_step(self, entity, node):
        """图片真实性检测动作：返回预计算的检测模型结果。

        结果来自 ``image_veracity`` 缓存（推理前已离线生成，避免运行时
        重复调用 heavy model）。
        """
        self.obs = self._resolve_image_path(node.image_path, self.image_veracity)

    def entity_step(self, entity, node):
        """图片实体识别动作：返回图片中包含的实体列表及置信度。

        结果来自 ``image_entity`` 缓存。若未识别到实体，返回失败提示。
        """

        image_path = '/'+node.image_path.split("//")[-1]
        image_path=image_path.replace("//","/")
        logging.info("entity_image_path=%s", image_path)
        info_list = self._resolve_image_path(node.image_path, self.image_entity)

        obs = "The image may contain following entities: "

        for it in info_list:
            if it["keyword"]!="":
                obs = obs + it["root"] + " "+it["keyword"] + " with a probability of " + str(it["score"])+"; "
            else:
                obs="Sorry, I failed to recognize the entity in the image."
        logging.info("entity_obs=%s", obs)
        return obs

    def vqa_step(self, question, node):
        """视觉问答动作：将 question + 图片送入 VQA 模型获取回答。

        使用 ``vqa`` role 的 LLM client，并传入当前节点绑定的图片。
        """
        from t2agent.models.registry import llm
        self.obs = llm(
            question,
            role="vqa",
            n=1,
            image_tensor=node.image_tensor,
            image_size=node.image_size,
        )[0]

    def step(self, actions, node):
        """执行环境动作，分发给对应的子工具。

        支持的 action 类型：
          - wikipedia[entity] / search[entity] / google[entity] → 搜索类
          - detect[image] → 图片真实性检测
          - vqa[question] → 视觉问答
          - entity[image] → 实体识别
          - finish[answer] → 终止 episode

        参数:
            actions: tuple(action_str, thought_line, action_line)。
                     action_str 用于工具分发；thought / action 仅透传。
            node: 当前节点，用于取 image_path / image_tensor 等。

        返回:
            tuple: (observation, reward, done, info)。
                   其中 reward 恒为 0（真实 reward 由 wrapper.get_reward 计算）。
        """
        done = False
        action, thought_line, action_line = actions
        action = action.strip()
        answer = None
        self.obs=""

        if action.startswith("wikipedia[") and action.endswith("]"):
            entity = action[len("wikipedia["):-1]
            self.search_step(entity)
        elif action.startswith("search[") and action.endswith("]"):
            entity = action[len("search["):-1]
            self.search_step(entity)
        elif action.startswith("google[") and action.endswith("]"):
            entity = action[len("google["):-1]
            self.search_step(entity)

        elif action.startswith("detect[") and action.endswith("]"):
            entity = action[len("detect["):-1]
            self.detect_step(entity, node)

        elif action.startswith("vqa[") and action.endswith("]"):
            entity = action[len("vqa["):-1]
            self.vqa_step(entity, node)
        elif action.startswith("entity[") and action.endswith("]"):
            entity = action[len("entity["):-1]
            self.obs = self.entity_step(entity,node)
        elif action.startswith("finish[") and action.endswith("]"):
            answer = action[len("finish["):-1]
            if answer.lower() in ["text refute", "image refute", "mismatch"]:
                done = True
                self.obs = f"Episode finished\n"
            elif answer.lower() in ["text support", "image support", "match"]:
                self.obs = self.mydict[answer.lower()]
            else:
                self.obs = "The Veracity cannot be judged based on the existing evidence."

        else:
            self.obs = "Invalid action: {}".format(action)

        self.steps += 1

        return self.obs, 0, done, {"steps": self.steps, "answer": answer}

    def get_time_info(self):
        """返回搜索耗时统计信息（调试用）。

        返回:
            dict: 含 call_speed（平均每次搜索耗时）、call_time（总耗时）、
            num_calls（搜索次数）。
        """
        speed = self.search_time / self.num_searches if self.num_searches else 0
        return {
            "call_speed": speed,
            "call_time": self.search_time,
            "num_calls": self.num_searches,
        }
