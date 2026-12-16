"""搜索后的**候选站点**块——P3 与 T 共用一份模板。

为什么需要它
------------
候选网址**不是用户给的**。任务只给一句话（``user_prompt``）+ 意图 +
被排除平台名单，**没有任何网址**；网址是运行时从搜索结果页上抽出来的
候选（``executor/steps/search.py`` 的 ``extract_candidates``），agent
被代码逐个指过去访问。

⚠️ **旧口径已撤（2026-12-07）**：这段块此前挂在**首轮 user** 消息后面，
表头写「任务提供的候选网址：」——那等于把运行时事实伪装成用户说的话
（真实用户不会念出一串盗版站与搜索引擎中转链）。现在块挂在**搜索之后
的那条观察**末尾：出处是搜索结果页，与它在页面上的实际位置一致。

口径
----
- **只列落地页**（``landed_url``）：那是候选被导航后确认的**真实站点
  地址**。百度结果给的 ``/link?url=<密文>`` 是搜索引擎的中转端点
  （解不开），列出来只是一串没有意义的跳转链；
- **没有落地页的候选不列**：导航超时/失败 ⇒ 没有可核验的站点地址 ⇒
  不编；
- 按访问顺序列，**按落地页去重**（两个访问点跳到同一个地址只列一次）；
- 标题按候选网址从 P1 ``candidates[].text`` 配（配不到就是空串）；
- 空 ``user_prompt`` ⇒ 不发 user 消息（这条判断不变）。

⚠️ **时序取舍**：落地页是**导航之后**才确认的事实，挂回搜索那一步是
有意为之（owner 2026-12-07 裁定）——目的是让模型的 ``goto`` 在上下文里
有出处。代价与 ``semantic`` 档的 ``keep`` 预筛同款：训练侧比推理时多
知道一点。**推理时模型看不到这一块**（搜索页链接清单只给前 20 条，
候选排在 61–89 位），所以这一块只作「出处」用，不作「决策依据」用。
"""

from __future__ import annotations

from typing import Iterable

#: 候选站点块的表头。**两段投影逐字共用**——改这里就够。
CANDIDATE_HEADER = "本次搜索抽到的候选站点："


def candidate_block(rows: Iterable[tuple[str, str]]) -> str:
    """``[(落地页, 标题), …]`` → 候选站点块；没有可列的 ⇒ 空串。

    **只列落地页**：空落地页（导航超时/失败 ⇒ 没有可核验的站点地址）
    直接不列——列搜索跳转链等于把搜索引擎的中转端点当成站点地址。

    标题为空时只列网址（老存档的 ``candidates[]`` 可能没配到标题）。
    标题里的换行折成空格——一行一个候选，别把块撑成多段。
    """
    seen: set[str] = set()
    lines: list[str] = []
    for url, title in rows:
        url = str(url or "").strip()
        if not url or url in seen:
            continue
        seen.add(url)
        label = " ".join(str(title or "").split())
        lines.append(f"{len(lines) + 1}. {url}" + (f"（{label}）" if label else ""))
    if not lines:
        return ""
    return CANDIDATE_HEADER + "\n" + "\n".join(lines)


def first_user_content(user_prompt: str) -> str:
    """首轮 user 消息的正文：**用户原话**。

    返回空串 = 不发这条消息（``user_prompt`` 为空）。用户一句话都不说
    不是合法事实（判断 4）。
    """
    return str(user_prompt or "")


__all__ = ["CANDIDATE_HEADER", "candidate_block", "first_user_content"]
