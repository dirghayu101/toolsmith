import asyncio

from client.llm_client import LLMClient


async def main():
    client = LLMClient()
    message = [{"role": "user", "content": "What's up?"}]
    await client.chat_completion(message, False)
    print("done")


asyncio.run(main())
