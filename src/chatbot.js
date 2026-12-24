'use strict';

const readline = require('node:readline');

// Load variables from a local .env file if one exists (Node 20.12+).
// Real environment variables always work too, and .env is optional.
try {
  process.loadEnvFile('.env');
} catch {
  // No .env file: the chatbot will run in demo mode unless
  // OPENAI_API_KEY is set in the environment.
}

const config = {
  apiKey: process.env.OPENAI_API_KEY || '',
  baseUrl: (process.env.OPENAI_BASE_URL || 'https://api.openai.com/v1').replace(/\/$/, ''),
  model: process.env.OPENAI_MODEL || 'gpt-4o-mini',
};

const SYSTEM_PROMPT = 'You are a friendly assistant. Answer clearly and concisely.';
const MAX_HISTORY_MESSAGES = 20;

function createHistory() {
  return [{ role: 'system', content: SYSTEM_PROMPT }];
}

// Keep the system prompt plus the most recent messages, so the
// conversation sent to the model does not grow forever.
function trimHistory(history) {
  if (history.length <= MAX_HISTORY_MESSAGES + 1) return history;
  return [history[0], ...history.slice(-MAX_HISTORY_MESSAGES)];
}

// A tiny rule-based reply used when no API key is set, so the
// project runs immediately. This is NOT an LLM.
function demoReply(message) {
  const text = message.toLowerCase();
  if (/\b(hello|hi|hey)\b/.test(text)) {
    return 'Hello! I am running in demo mode. Add an API key to chat with a real LLM.';
  }
  if (text.includes('your name')) {
    return 'I am the basic chatbot from the my-first-llm project.';
  }
  if (text.includes('joke')) {
    return 'Why do programmers prefer dark mode? Because light attracts bugs.';
  }
  if (/\b(bye|goodbye)\b/.test(text)) {
    return 'Bye! Type /exit to close the chat.';
  }
  return `Demo mode received: "${message}". Set OPENAI_API_KEY in a .env file for real LLM replies.`;
}

// Send the conversation history to any OpenAI-compatible chat API
// and return the assistant's reply.
async function askLLM(history) {
  const response = await fetch(`${config.baseUrl}/chat/completions`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${config.apiKey}`,
    },
    body: JSON.stringify({
      model: config.model,
      messages: history,
      temperature: 0.7,
    }),
  });

  if (!response.ok) {
    throw new Error(`LLM API error ${response.status}: ${await response.text()}`);
  }

  const data = await response.json();
  const reply = data.choices?.[0]?.message?.content;
  if (!reply) {
    throw new Error('The LLM API returned no reply.');
  }
  return reply.trim();
}

async function main() {
  console.log('Basic LLM Chatbot');
  console.log(
    config.apiKey
      ? `Mode: LLM (${config.model} via ${config.baseUrl})`
      : 'Mode: demo (no OPENAI_API_KEY set)',
  );
  console.log('Commands: /help, /clear, /exit\n');

  const rl = readline.createInterface({
    input: process.stdin,
    output: process.stdout,
  });

  let history = createHistory();
  process.stdout.write('You: ');

  for await (const line of rl) {
    const message = line.trim();

    if (message === '/exit' || message === '/quit') break;

    if (message === '/help') {
      console.log('\n/help  Show this help');
      console.log('/clear Forget the conversation so far');
      console.log('/exit  Quit\n');
    } else if (message === '/clear') {
      history = createHistory();
      console.log('\nConversation cleared.\n');
    } else if (message) {
      history.push({ role: 'user', content: message });
      history = trimHistory(history);
      try {
        const reply = config.apiKey ? await askLLM(history) : demoReply(message);
        history.push({ role: 'assistant', content: reply });
        console.log(`\nBot: ${reply}\n`);
      } catch (error) {
        history.pop(); // Do not keep a user message that got no reply.
        console.error(`\nError: ${error.message}\n`);
      }
    }

    process.stdout.write('You: ');
  }

  rl.close();
  console.log('\nBye!');
}

if (require.main === module) {
  main().catch((error) => {
    console.error(error);
    process.exitCode = 1;
  });
}

module.exports = { createHistory, trimHistory, demoReply };
