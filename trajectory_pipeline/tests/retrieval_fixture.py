from trajectory_pipeline.executor.steps.search import Candidate
from trajectory_pipeline.tests.unit.test_hermes_player import _sample

TITLE = "武林外传"
PROMPT = "找到电视剧《武林外传》全集在线观看的可播放网址"
URL = "https://video.test/episode/1"
OTHER = "https://second.test/episode/1"
HOSTS = frozenset({"video.test", "second.test"})
PAGE = dict(url=URL, page_title="《武林外传》 第1集", video_tag_count=1,
            body_text="武林外传（电视剧）\n正在播放《武林外传》 第1集\n1-36\n37-72\n73-80\n02 03")
SAMPLES = [_sample(2.93, framesDecoded=72), _sample(4.93, framesDecoded=123)]
CANDIDATES = (Candidate(URL, "", 5), Candidate(OTHER, "武林外传 电视剧", 9))
CASES = {
    "single": (CANDIDATES[:1], [5], URL),
    "multiple": (CANDIDATES, [9, 5], OTHER),
    "refused": (CANDIDATES, None, URL),
    "empty": ((), [], None),
    "interrupted": (CANDIDATES, [5], None),
}
