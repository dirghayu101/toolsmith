# Code Improvement Tips

- Check required settings at startup. Reading the key with a clear error right when the program starts (or letting OpenAI() fail early) is a good habit. Without it, you find out about a missing key three steps into an agent run, buried in a stack trace.
