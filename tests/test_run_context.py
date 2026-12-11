from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from mistralai.extra.run.context import RunContext


@pytest.mark.asyncio
async def test_prepare_agent_request_uses_async_update() -> None:
    beta_client = MagicMock()
    beta_client.agents.get_async = AsyncMock(return_value=SimpleNamespace(tools=[]))
    beta_client.agents.update_async = AsyncMock(return_value=None)
    beta_client.agents.update = MagicMock(
        side_effect=AssertionError("sync agents.update() should not be called")
    )

    async with RunContext(agent_id="ag_1") as ctx:
        req = await ctx.prepare_agent_request(beta_client=beta_client)

    assert req["agent_id"] == "ag_1"
    beta_client.agents.get_async.assert_awaited_once_with(agent_id="ag_1")
    beta_client.agents.update_async.assert_awaited_once_with(
        agent_id="ag_1",
        tools=[],
        completion_args=None,
    )
    beta_client.agents.update.assert_not_called()
