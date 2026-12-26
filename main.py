import asyncio

from client.llm_client import LLMClient


async def main():
    client = LLMClient()
    message = [{"role": "user", "content": "What's up?"}]
    async for event in client.chat_completion(message, True):
        print(event)
    print("done")


asyncio.run(main())
