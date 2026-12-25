"""Evidence limits for assertions in single-title retrieval answers."""

import re
import unicodedata

_LIMIT = re.compile(
    r"是否|能否|有无|不代表|不等于|≠|不意味着|不保证|不确定|不清楚|未知|待核实|可能|"
    r"没有证据|不敢保证|未经验证|未作验证|无法据此|没有逐集|未能逐集|不一定|不承诺|"
    r"(?:未能?|没有|无法|不能|尚未|没法|难以|不可|不能据此)(?:逐集|全部|进一步|据此)?"
    r"(?:确认|断言|确定|断定|验证|核实|保证|判断|证明|推断|实测|检查|核验)|未逐集"
)
_SERIES = r"(?:全集|全剧|每一?集|全\d+集|所有(?:剧)?集|全部(?:\d+集)?|\d+集(?:均|都|全))"
_CLAIMS = {
    "unsupported_no_login": r"(?:无需|无须|不用|不必|不需要|免|不要求|不强制)(?:先)?登录|"
                            r"(?:未|不|没(?:有)?)登录(?:状态下)?(?:也|仍然?|就)?(?:可|能|播放成功)|"
                            r"游客(?:模式|身份)?(?:也|就)?(?:可|能)",
    "unsupported_login_required": r"(?<![不无])(?:需要|必须|要求|需|强制|请先)(?:先)?登录|"
                                  r"登录后?才(?:可|能)|不登录(?:无法|不能)",
    "unsupported_paid_access": r"(?<![不无])(?:需要|必须|需)(?:开通)?(?:付费|会员|VIP|购买)|"
                               r"(?:会员|VIP)专享|付费后?才(?:可|能)",
    "unsupported_free_scope": r"(?<![非不])免费(?!试看|试播|预览|范围|情况|与否)|"
                              r"(?:无需|无须|不用|不必|不需要|免)(?:付费|购买|开通|会员|VIP)|"
                              r"(?:非会员|普通用户).{0,5}(?:可看|能看|可观看)",
    "unsupported_series_access": _SERIES + r".{0,12}(?<![不无])(?:可(?:以)?(?:正常)?(?:播|看|观看)|能(?:播|看|观看)|"
                                 r"免费|已验证|跳转观看|独立.{0,3}链接|均有.{0,3}链接)|"
                                 r"(?:免费|可观看|可看|可播放|看完).{0,6}(?:全集|全剧)|"
                                 r"逐集.{0,3}验证(?!范围|计划|需要)",
    "unsupported_full_playback": r"(?:全片|完整(?:版|正片|影片)).{0,6}(?:可播|可看|可观看|能看)|"
                                 r"(?<![不无])(?:可以?|能|已).{0,5}(?:观看全片|完整(?:播放|观看)|看完(?:全片|整集))",
    "unsupported_playback": r"(?:已验证.{0,5}正片|成功播放|播放成功|(?<![不无])可(?:以)?(?:正常)?播放|正片可播|已进入正片)",
}
_PATTERNS = {key: re.compile(value, re.I) for key, value in _CLAIMS.items()}


def claim_findings(text: str, facts: list[dict]) -> list[dict]:
    """A successful sample establishes neither account state nor viewing entitlement."""
    verified = any(f["success"] for f in facts)
    reasons = {str(f.get("reason")) for f in facts}
    barrier = next(iter(reasons)) if len(reasons) == 1 and not verified else None
    contradictions = {
        "login_required": {"unsupported_no_login", "unsupported_playback"},
        "subscription_wall": {"unsupported_free_scope", "unsupported_playback", "unsupported_full_playback"},
        "partial_free": {"unsupported_full_playback", "unsupported_series_access"},
        "wrong_content": {"unsupported_playback", "unsupported_full_playback"},
    }
    results = []
    body = re.sub(r'https?://[^\s）)\]。，、；！【】]+', "", text)
    for quote in re.split(r"[。！？；\n，,;]|不过|但是?|然而", body):
        clause = re.sub(r"[\s*_~\x60]", "", unicodedata.normalize("NFKC", quote))
        if not clause or _LIMIT.search(clause):
            continue
        for code, pattern in _PATTERNS.items():
            if code == "unsupported_playback" and verified:
                continue
            if code == "unsupported_login_required" and barrier == "login_required":
                continue
            if code == "unsupported_paid_access" and barrier == "subscription_wall":
                continue
            if not pattern.search(clause):
                continue
            conflict = code in contradictions.get(barrier, ())
            results.append(dict(code=code, state="conflicting" if conflict else "unverified",
                                quote=quote.strip(" \t-*（）()"), evidence=barrier or "unknown"))
    return results
