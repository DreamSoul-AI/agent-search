import asyncio

import pytest

from agentexp.progress import activity, progress, progress_output


async def test_progress_is_opt_in_and_preserves_errors(capsys):
    progress('hidden')
    async with activity('hidden'):
        pass
    assert not capsys.readouterr().err
    with progress_output():
        with pytest.raises(RuntimeError, match='failure'):
            async with activity('operation'):
                raise RuntimeError('failure')
        with pytest.raises(asyncio.CancelledError):
            async with activity('cancelled'):
                raise asyncio.CancelledError()
    output = capsys.readouterr().err
    assert 'operation: started' in output and 'interrupted/error' in output
    assert 'cancelled: interrupted/error' in output
    progress('hidden again')
    assert not capsys.readouterr().err
