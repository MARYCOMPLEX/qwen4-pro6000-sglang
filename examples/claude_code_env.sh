# Example Claude Code environment variables for Qwen4-35B-A3B BF16 on SGLang
export ANTHROPIC_BASE_URL="https://YOUR_ENDPOINT_DOMAIN"
export ANTHROPIC_AUTH_TOKEN="sk-qwen4-YOUR_API_KEY"
export ANTHROPIC_MODEL="qwen4-35b-a3b-heretic"
export ANTHROPIC_DEFAULT_OPUS_MODEL="qwen4-35b-a3b-heretic"
export ANTHROPIC_DEFAULT_SONNET_MODEL="qwen4-35b-a3b-heretic"
export ANTHROPIC_DEFAULT_HAIKU_MODEL="qwen4-35b-a3b-heretic"
export ANTHROPIC_REASONING_MODEL="qwen4-35b-a3b-heretic"
# Set auto-compact window to ~90% of your SGLang pure-BF16 KV pool (745,536 -> 670,000; 822,720 -> 740,000)
export CLAUDE_CODE_AUTO_COMPACT_WINDOW="670000"
export CLAUDE_AUTOCOMPACT_PCT_OVERRIDE="90"
export API_TIMEOUT_MS="600000"
