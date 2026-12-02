import asyncio

import pytest

from litellm.exceptions import Timeout
from litellm.timeout import timeout


@pytest.mark.asyncio
async def test_async_force_timeout_overrides_decorator_timeout_to_allow_completion() -> None:
    @timeout(0.0)
    async def slow_enough_to_yield(model: str, force_timeout: float | None = None) -> str:
        await asyncio.sleep(0)
        return "ok"

    result = await slow_enough_to_yield(model="gpt-4o", force_timeout=5.0)
    assert result == "ok"


@pytest.mark.asyncio
async def test_async_request_timeout_overrides_decorator_timeout_to_allow_completion() -> None:
    @timeout(0.0)
    async def slow_enough_to_yield(model: str, request_timeout: float | None = None) -> str:
        await asyncio.sleep(0)
        return "ok"

    result = await slow_enough_to_yield(model="gpt-4o", request_timeout=5.0)
    assert result == "ok"


@pytest.mark.asyncio
async def test_async_force_timeout_takes_precedence_over_request_timeout() -> None:
    @timeout(5.0)
    async def slow_enough_to_yield(
        model: str,
        force_timeout: float | None = None,
        request_timeout: float | None = None,
    ) -> str:
        await asyncio.sleep(0)
        return "ok"

    with pytest.raises(Timeout, match="longer than 0.0 second\\(s\\)"):
        await slow_enough_to_yield(model="gpt-4o", force_timeout=0.0, request_timeout=5.0)


@pytest.mark.asyncio
async def test_async_none_force_timeout_falls_back_to_request_timeout() -> None:
    @timeout(5.0)
    async def slow_enough_to_yield(
        model: str,
        force_timeout: float | None = None,
        request_timeout: float | None = None,
    ) -> str:
        await asyncio.sleep(0)
        return "ok"

    with pytest.raises(Timeout, match="longer than 0.0 second\\(s\\)"):
        await slow_enough_to_yield(model="gpt-4o", force_timeout=None, request_timeout=0.0)


@pytest.mark.asyncio
async def test_async_none_force_timeout_falls_back_to_decorator_timeout() -> None:
    @timeout(0.0)
    async def slow_enough_to_yield(model: str, force_timeout: float | None = None) -> str:
        await asyncio.sleep(0)
        return "ok"

    with pytest.raises(Timeout, match="longer than 0.0 second\\(s\\)"):
        await slow_enough_to_yield(model="gpt-4o", force_timeout=None)


@pytest.mark.asyncio
async def test_async_none_request_timeout_falls_back_to_decorator_timeout() -> None:
    @timeout(0.0)
    async def slow_enough_to_yield(model: str, request_timeout: float | None = None) -> str:
        await asyncio.sleep(0)
        return "ok"

    with pytest.raises(Timeout, match="longer than 0.0 second\\(s\\)"):
        await slow_enough_to_yield(model="gpt-4o", request_timeout=None)
