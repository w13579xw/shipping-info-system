# -*- coding: utf-8 -*-
"""
轻量级线程安全滑动窗口 IP 限流器（防刷护栏）
"""

import threading
import time
from collections import defaultdict, deque
from typing import Deque, Dict, Tuple


class SlidingWindowRateLimiter:
    def __init__(self, max_per_hour: int = 30, max_per_day: int = 80):
        self.max_per_hour = max_per_hour
        self.max_per_day = max_per_day
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check_and_record(self, client_ip: str) -> Tuple[bool, str]:
        if self.max_per_hour <= 0 and self.max_per_day <= 0:
            return True, ""

        now = time.time()
        hour_ago = now - 3600
        day_ago = now - 86400

        with self._lock:
            q = self._hits[client_ip]
            while q and q[0] < day_ago:
                q.popleft()

            if self.max_per_day > 0 and len(q) >= self.max_per_day:
                return False, f"请求过于频繁：单 IP 每日上限 {self.max_per_day} 次，请明日再试。"

            hour_count = sum(1 for ts in q if ts >= hour_ago)
            if self.max_per_hour > 0 and hour_count >= self.max_per_hour:
                return False, f"请求过于频繁：单 IP 每小时上限 {self.max_per_hour} 次，请稍后再试。"

            q.append(now)
            return True, ""


def get_client_ip(request) -> str:
    xff = request.META.get("HTTP_X_FORWARDED_FOR")
    if xff:
        return xff.split(",")[0].strip()
    return request.META.get("REMOTE_ADDR", "127.0.0.1")
