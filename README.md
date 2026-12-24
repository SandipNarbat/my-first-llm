# my-first-llm

My first LLM project: a basic command-line chatbot in Node.js, with
zero dependencies. It talks to any OpenAI-compatible chat API, and it
also runs in a simple demo mode with no API key, so you can try it
immediately.

## Requirements

- Node.js 18 or newer (for the built-in `fetch`)

## Run it in demo mode (no API key)

```bash
npm start
```

Demo mode uses a few hard-coded replies. It is not an LLM; it just
proves the chat loop works.

## Run it with a real LLM

1. Copy the example environment file:

   ```bash
   cp .env.example .env
   ```

2. Edit `.env` and set your API key:

   ```text
   OPENAI_API_KEY=your-api-key-here
   OPENAI_MODEL=gpt-4o-mini
   ```

3. Start the chatbot:

   ```bash
   npm start
   ```

Never commit your `.env` file or share your API key. `.env` is
already listed in `.gitignore`.

### Use a local model instead (free)

Any OpenAI-compatible server works. For example, with
[Ollama](https://ollama.com) running locally:

```text
OPENAI_API_KEY=ollama
OPENAI_BASE_URL=http://localhost:11434/v1
OPENAI_MODEL=llama3.1
```

## Commands

- `/help` - show the available commands
- `/clear` - forget the conversation so far
- `/exit` - quit

## How it works

The whole chatbot is in `src/chatbot.js`:

1. It keeps a `history` array of messages: one `system` prompt, then
   alternating `user` and `assistant` messages. That array is how the
   model remembers the conversation.
2. Each time you type a message, it is added to `history` and the
   full history is sent to the model's `/chat/completions` endpoint.
3. The model's reply is printed and added to `history`, so the next
   answer can build on it.
4. History is trimmed to the last 20 messages so requests stay small.

## Next steps to try

- Change `SYSTEM_PROMPT` to give the bot a personality.
- Add streaming so replies appear word by word.
- Save the conversation to a file.
- Build a small web UI on top of the same `askLLM` function.
