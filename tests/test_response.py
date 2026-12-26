from client.response import EventType, TokenUsage


def test_tokenUsageAdd_twoUsages_sumsEveryField():
    # Arrange: set up the inputs
    first = TokenUsage(
        prompt_tokens=10, completion_tokens=5, total_tokens=15, cached_tokens=2
    )
    second = TokenUsage(
        prompt_tokens=1, completion_tokens=2, total_tokens=3, cached_tokens=4
    )

    # Act: run the code being tested
    result = first + second

    # Assert: check the result
    assert result == TokenUsage(
        prompt_tokens=11, completion_tokens=7, total_tokens=18, cached_tokens=6
    )


def test_eventType_differentMembers_areNotEqual():
    assert EventType.TEXT_DELTA != EventType.ERROR
