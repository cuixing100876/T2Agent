"""Wikipedia 搜索与结果解析工具。"""

import logging
import re
import time
import requests
from urllib.parse import quote


def clean_str(p):
    """用 unicode-escape round-trip 处理部分页面文本的编码异常。"""
    try:
        return p.encode().decode("unicode-escape").encode("latin1").decode("utf-8")
    except UnicodeDecodeError:
        return p


def remove_symbols(input_string):
    """剥离标点但保留单词字符、空白、``- . / : ( ) '``。

    用于把自由文本清洗成可搜索的 query，但**不**激进地去掉括号——
    括号是 disambiguation title 的一部分（比如 ``Jake Davis (hacker)``），
    去掉了 wikipedia 就搜不到。
    """
    if input_string is None:
        return ""
    if not isinstance(input_string, str):
        input_string = str(input_string)
    result = re.sub(r"[^\w\s\-\./:()']", " ", input_string, flags=re.UNICODE)
    result = re.sub(r"\s+", " ", result, flags=re.UNICODE).strip()
    return result


def get_page_obs(page):
    """把抓回来的 wikipedia 页面压缩成前 5 句的摘要。"""
    paragraphs = page.split("\n")
    paragraphs = [p.strip() for p in paragraphs if p.strip()]
    sentences = []
    for p in paragraphs:
        sentences += p.split('. ')
    sentences = [s.strip() + '.' for s in sentences if s.strip()]
    return ' '.join(sentences[:5])


def search_wiki(entity):
    """请求 wikipedia 搜索，带指数退避的重试循环。

    返回搜索结果页的原始 HTML 字符串。wikipedia 把零命中搜索重定向到
    "no results" 页，所以返回空字符串是不可能的——只有所有重试都
    raise 时才会返回 None。
    """
    entity_ = quote(entity, safe="()")
    search_url = f"https://en.wikipedia.org/w/index.php?search={entity_}"
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
                      '(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
    }
    max_retries = 10
    retry_delay = 1

    for attempt in range(max_retries):
        try:
            response = requests.get(search_url, headers=headers, timeout=10)
            return response.text
        except requests.exceptions.RequestException as e:
            if attempt < max_retries - 1:
                logging.warning("wiki_search_retry delay=%s error=%s", retry_delay, e)
                time.sleep(retry_delay)
                retry_delay *= 2
            else:
                raise

    return None
