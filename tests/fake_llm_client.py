class FakeLLM:
    """Stands in for LLMClient: gives back prepared events, with no network."""

    def __init__(self, *events):
        self.events = events
        self.received_messages = None
        self.is_closed = False

    async def chat_completion(self, messages, stream=True):
        self.received_messages = messages
        for event in self.events:
            yield event

    async def close(self):
        self.is_closed = True
