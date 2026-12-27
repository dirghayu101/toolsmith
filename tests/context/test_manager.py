from context.manager import ContextManager


def test_getMessages_newConversation_hasOnlySystemPrompt():
    context = ContextManager()

    messages = context.get_messages()

    assert [message["role"] for message in messages] == ["system"]


def test_getMessages_afterOneExchange_keepsMessagesInOrder():
    context = ContextManager()
    context.add_user_message("Hi")
    context.add_assistant_message("Hello")

    messages = context.get_messages()

    assert messages[1:] == [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
    ]
