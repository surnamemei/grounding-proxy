"""Checkable tokens in a piece of text: clock times, dates, weekdays, numbers and ids (Chinese and English).

tokens(text) -> {"time": {minutes of day}, "date": {(month, day)}, "wd": {0..6}, "num": {int}, "id": {str}}
An hour written without am/pm gives both readings. Pure standard library.
"""
import re
from datetime import datetime

CN = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}


def cn2int(s):
    s = str(s)
    if s.isdigit():
        return int(s)
    if not s:
        return None
    if "十" in s:
        a, _, b = s.partition("十")
        a = CN.get(a, 1) if a else 1
        b = CN.get(b, 0) if b else 0
        return a * 10 + b
    if all(c in CN for c in s):
        return int("".join(str(CN[c]) for c in s))
    return None


NUM = r"[0-9]{1,2}|[一二两三四五六七八九十]{1,3}"
EN_M = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]
EN_MS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
WD_EN = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
WD_EN_S = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
WD_ZH = {"一": 0, "二": 1, "三": 2, "四": 3, "五": 4, "六": 5, "日": 6, "天": 6}

R_TZ = re.compile(r"(?:UTC|GMT)\s*[+-]\s*\d{1,2}(?::\d{2})?|\b[A-Z][a-z]+/[A-Z][A-Za-z_]+\b|\b[A-Z]{2,4}T\b", re.I)
R_ISO = re.compile(r"(20\d\d)-(\d{1,2})-(\d{1,2})(?:[T ](\d{1,2}):(\d{2}))?")
R_HM = re.compile(r"(上午|下午|晚上|中午|早上|傍晚|凌晨)?\s*(\d{1,2})[:：](\d{2})\s*(am|pm|a\.m\.|p\.m\.)?", re.I)
R_HAMPM = re.compile(r"\b(\d{1,2})\s*(am|pm|a\.m\.|p\.m\.)", re.I)
R_ZHT = re.compile(r"(上午|下午|晚上|中午|早上|傍晚|凌晨)?\s*(" + NUM + r")\s*点\s*(半|一刻|三刻|([0-9]{1,2}|[零〇一二三四五六七八九十]{1,3})\s*分?)?")
# durations ("还有五个多小时", "in 45 minutes") are arithmetic on the clock, not values a receipt holds: not checked
R_DUR = re.compile(r"(?<![0-9一二两三四五六七八九十])([0-9]{1,3}|[一二两三四五六七八九十半]{1,3})\s*(个)?\s*(多|半)?\s*(小时|钟头|分钟|天|周|星期|个月|年)(?!\s*[0-9])|"
                   r"\b\d{1,3}(\.\d+)?\s*(hours?|hrs?|minutes?|mins?|days?|weeks?|months?|years?)\b", re.I)
R_ZHD = re.compile(r"(" + NUM + r")\s*月\s*(" + NUM + r"|[0-9]{1,2}|[一二三]?十[一二三四五六七八九]?)\s*[日号]")
R_END = re.compile(r"\b(" + "|".join(EN_M + EN_MS) + r")\.?\s+(\d{1,2})(?:st|nd|rd|th)?\b|\b(\d{1,2})(?:st|nd|rd|th)?\s+(" + "|".join(EN_M) + r")\b", re.I)
R_WD = re.compile(r"(?:周|星期|礼拜)([一二三四五六日天])|\b(" + "|".join(WD_EN) + r")s?\b|\b(" + "|".join(WD_EN_S) + r")\b", re.I)
R_ID = re.compile(r"#([A-Za-z]*\d+[A-Za-z0-9_-]*)")
R_ZHCNT = re.compile(r"(?<![一二两三四五六七八九十0-9])([0-9]{1,3}|[二两三四五六七八九]?十[一二三四五六七八九]?|[一二两三四五六七八九])\s*(?:个|项|条|件|次|份|位|样|处)")
R_NUM = re.compile(r"(?<![\d:.])(\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\d:])")


def _hour_set(h, m, mark):
    mark = (mark or "").lower().replace(".", "")
    if mark in ("pm", "下午", "晚上", "傍晚") and h < 12:
        return {(h + 12) * 60 + m}
    if mark in ("am", "上午", "早上", "凌晨"):
        return {(h % 12) * 60 + m}
    if mark == "中午":
        return {(h if h >= 11 else h + 12) * 60 + m}
    return {h * 60 + m, ((h + 12) % 24) * 60 + m} if h <= 12 else {h * 60 + m}


def empty():
    return {"time": set(), "date": set(), "wd": set(), "id": set(), "num": set()}


def tokens(text, counts=True):
    t = R_TZ.sub(" ", str(text or ""))
    out = empty()
    t = R_DUR.sub(lambda m: " " * len(m.group(0)), t)

    def eat(rx, fn):
        nonlocal t

        def rep(m):
            fn(m)
            return " " * len(m.group(0))
        t = rx.sub(rep, t)

    def iso(m):
        out["date"].add((int(m.group(2)), int(m.group(3))))
        out["num"].add(int(m.group(1)))
        try:
            out["wd"].add(datetime(int(m.group(1)), int(m.group(2)), int(m.group(3))).weekday())
        except ValueError:
            pass
        if m.group(4):
            out["time"].add(int(m.group(4)) * 60 + int(m.group(5)))
    eat(R_ISO, iso)
    eat(R_HM, lambda m: out["time"].update(_hour_set(int(m.group(2)), int(m.group(3)), m.group(4) or m.group(1))))
    eat(R_HAMPM, lambda m: out["time"].update(_hour_set(int(m.group(1)), 0, m.group(2))))

    def zht(m):
        h = cn2int(m.group(2))
        mm = 0
        if h is None or h > 24:
            return
        if not m.group(2).isdigit() and not m.group(1) and not m.group(3):
            return          # '一点' alone is usually 'a little', not one o'clock
        if m.group(3) == "半":
            mm = 30
        elif m.group(3) == "一刻":
            mm = 15
        elif m.group(3) == "三刻":
            mm = 45
        elif m.group(4):
            mm = cn2int(m.group(4)) or 0
        out["time"].update(_hour_set(h, mm, m.group(1)))
    eat(R_ZHT, zht)

    def zhd(m):
        a, b = cn2int(m.group(1)), cn2int(m.group(2))
        if a and b:
            out["date"].add((a, b))
    eat(R_ZHD, zhd)

    def end(m):
        if m.group(1):
            mo, d = m.group(1).lower(), int(m.group(2))
        else:
            mo, d = m.group(4).lower(), int(m.group(3))
        mi = (EN_M.index(mo) if mo in EN_M else EN_MS.index(mo[:3])) + 1
        out["date"].add((mi, d))
    eat(R_END, end)

    def wd(m):
        if m.group(1):
            out["wd"].add(WD_ZH[m.group(1)])
        elif m.group(2):
            out["wd"].add(WD_EN.index(m.group(2).lower()))
        else:
            out["wd"].add(WD_EN_S.index(m.group(3).lower()))
    eat(R_WD, wd)

    def zhcnt(m):
        v = cn2int(m.group(1))
        if v is not None and v >= 2:
            out["num"].add(v)
    if counts:
        eat(R_ZHCNT, zhcnt)
    eat(R_ID, lambda m: out["id"].add(m.group(1).lower()))
    eat(R_NUM, lambda m: out["num"].add(int(m.group(1).replace(",", ""))))
    return out


def merge(dst, src):
    for k in dst:
        dst[k] |= src[k]
    return dst
