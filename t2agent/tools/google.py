"""Google 侧 web 工具：URL 文本抽取与相关证据过滤。"""

import logging
import os

from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright


def _extract_with_page(page, url):
    """在已打开的 Playwright page 上抓取 URL。"""
    try:
        page.goto(url, timeout=60000)
        page.wait_for_load_state('domcontentloaded')
        content = page.content()
        soup = BeautifulSoup(content, 'html.parser')
        for script in soup(["script", "style"]):
            script.decompose()
        text = ' '.join(soup.stripped_strings)
        return text
    except Exception as e:
        logging.warning("extract_text_failed url=%s error=%s", url, e)
        return None


def extract_text_from_url(url, page=None):
    """用无头 chromium 抓取 URL，去掉 <script>/<style>，返回页面可见
    文本（用空白拼接）。失败时返回 None。

    如果传入 ``page``（playwright 的 Page 对象），则复用该 page，
    否则新建一个浏览器实例。在循环里抓取多个链接时，建议由调用方
    统一创建 browser/page 并传进来，避免每次重启 Chromium。
    """
    if page is not None:
        return _extract_with_page(page, url)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        try:
            return _extract_with_page(page, url)
        finally:
            browser.close()


def find_relevant_text_by_similarity(text, query):
    """让 LLM (judge role) 做两件事：(a) 判断 ``text`` 里是否含 ``query``
    的证据；(b) 如果有就抽出来。返回抽出的证据文本；如果模型判定
    "no information" 则返回 ``""``。

    LLM 调用通过 ``t2agent.models.registry`` 的 judge role 执行。
    """
    from t2agent.models.registry import llm

    question = (
        "Given a claim and evidence text. Determine the authenticity of the claim "
        "and provide the evidence in the text. If no relevant information is find, "
        "please return 'no information'. \n"
        f" Claim:{query}\n Evidence: {text}. "
    )
    output = llm(question, role="judge", n=1, temperature=0)[0]
    if "no information" in output:
        return ""
    return output
