export interface Env {
  AI_PROMPT_CACHE: KVNamespace;
  AI_API_KEY?: string;
  AI_BASE_URL?: string;
  AI_MODEL?: string;
  AI_FALLBACK_MODEL?: string;
  AI_FALLBACK_BASE_URL?: string;
  AI_FALLBACK_API_KEY?: string;
  AI_MAX_TOKENS?: string;
  AI_TEMPERATURE?: string;
  ALLOWED_ORIGINS?: string;
}
