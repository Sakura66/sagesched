"""
双预算：interactive（仅 short）与 heavy（medium/long/xlong）独立计数，互不挤占。
heavy 可按 bucket 限制在总池中的占比。
"""

from __future__ import annotations

_UNLIMITED = 10**18


def _coerce_max(v: int | str) -> int:
    if v in ("unlimited", -1) or (
        isinstance(v, str) and str(v).lower() == "unlimited"
    ):
        return _UNLIMITED
    x = int(v)
    return _UNLIMITED if x < 0 else max(1, x)


def _norm_heavy_bucket(bucket: str) -> str:
    b = str(bucket or "medium").lower()
    if b in ("medium", "long", "xlong"):
        return b
    return "medium"


class DualTokenBudget:
    def __init__(self, interactive_max: int, heavy_max: int) -> None:
        self._i_max = _coerce_max(interactive_max)
        self._h_max = _coerce_max(heavy_max)
        self._i_cur = 0
        self._h_cur = 0
        self._h_medium_cur = 0
        self._h_long_cur = 0
        self._h_xlong_cur = 0
        self._max_share_xlong = 1.0
        self._max_share_long = 1.0
        self._min_share_medium = 0.0

    @property
    def interactive_max(self) -> int:
        return self._i_max

    @property
    def heavy_max(self) -> int:
        return self._h_max

    @property
    def interactive_current(self) -> int:
        return self._i_cur

    @property
    def heavy_current(self) -> int:
        return self._h_cur

    @property
    def heavy_medium_current(self) -> int:
        return self._h_medium_cur

    @property
    def heavy_long_current(self) -> int:
        return self._h_long_cur

    @property
    def heavy_xlong_current(self) -> int:
        return self._h_xlong_cur

    def set_interactive_max(self, v: int | str) -> None:
        self._i_max = _coerce_max(v)

    def set_heavy_max(self, v: int | str) -> None:
        self._h_max = _coerce_max(v)

    def set_heavy_tier_caps(
        self,
        max_share_xlong: float,
        max_share_long: float,
        min_share_medium: float,
    ) -> None:
        self._max_share_xlong = max(0.0, min(1.0, float(max_share_xlong)))
        self._max_share_long = max(0.0, min(1.0, float(max_share_long)))
        self._min_share_medium = max(0.0, min(1.0, float(min_share_medium)))

    def reset_usage(self) -> None:
        self._i_cur = 0
        self._h_cur = 0
        self._h_medium_cur = 0
        self._h_long_cur = 0
        self._h_xlong_cur = 0

    def try_reserve_interactive(self, cost: int, *, bypass_cap: bool = False) -> bool:
        cost = max(0, int(cost))
        if bypass_cap:
            self._i_cur += cost
            return True
        if self._i_cur + cost <= self._i_max:
            self._i_cur += cost
            return True
        return False

    def _heavy_bucket_allows(self, cost: int, bucket: str) -> bool:
        if self._h_max >= _UNLIMITED - 1:
            return True
        hm = float(self._h_max)
        bk = _norm_heavy_bucket(bucket)
        if bk == "xlong":
            if (self._h_xlong_cur + cost) / hm > self._max_share_xlong + 1e-12:
                return False
        if bk == "long":
            if (self._h_long_cur + cost) / hm > self._max_share_long + 1e-12:
                return False
        if bk in ("long", "xlong"):
            long_x = self._h_long_cur + self._h_xlong_cur + cost
            if long_x / hm > (1.0 - self._min_share_medium) + 1e-12:
                return False
        return True

    def _add_heavy_bucket(self, bucket: str, cost: int) -> None:
        bk = _norm_heavy_bucket(bucket)
        if bk == "medium":
            self._h_medium_cur += cost
        elif bk == "long":
            self._h_long_cur += cost
        else:
            self._h_xlong_cur += cost

    def _sub_heavy_bucket(self, bucket: str, cost: int) -> None:
        bk = _norm_heavy_bucket(bucket)
        if bk == "medium":
            self._h_medium_cur = max(0, self._h_medium_cur - cost)
        elif bk == "long":
            self._h_long_cur = max(0, self._h_long_cur - cost)
        else:
            self._h_xlong_cur = max(0, self._h_xlong_cur - cost)

    def can_reserve_heavy(
        self, cost: int, bucket: str = "medium", *, bypass_tier_caps: bool = False
    ) -> bool:
        """不修改状态：是否可同时通过总池与（可选）tier 占比检查。"""
        cost = max(0, int(cost))
        if self._h_cur + cost > self._h_max:
            return False
        if bypass_tier_caps:
            return True
        return self._heavy_bucket_allows(cost, bucket)

    def try_reserve_heavy(
        self, cost: int, bucket: str = "medium", *, bypass_tier_caps: bool = False
    ) -> bool:
        cost = max(0, int(cost))
        if self._h_cur + cost > self._h_max:
            return False
        if not bypass_tier_caps and not self._heavy_bucket_allows(cost, bucket):
            return False
        self._h_cur += cost
        self._add_heavy_bucket(bucket, cost)
        return True

    def release_interactive(self, cost: int) -> None:
        cost = max(0, int(cost))
        self._i_cur = max(0, self._i_cur - cost)

    def release_heavy(self, cost: int, bucket: str = "medium") -> None:
        cost = max(0, int(cost))
        self._h_cur = max(0, self._h_cur - cost)
        self._sub_heavy_bucket(bucket, cost)
