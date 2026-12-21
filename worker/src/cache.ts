import type { Env } from "./env";
import type { SuggestionKind } from "./generated/assistant-data";

export const GLOBAL_KINDS: ReadonlySet<SuggestionKind> = new Set(["project"]);

export function cacheKey(
  version: string,
  kind: SuggestionKind,
  aoiId?: string,
): string {
  if (kind === "project" || !aoiId) return `${version}:${kind}`;
  return `${version}:${aoiId}:${kind}`;
}

export async function getCached(
  env: Env,
  version: string,
  kind: SuggestionKind,
  aoiId?: string,
): Promise<string | null> {
  try {
    return await env.AI_PROMPT_CACHE.get(cacheKey(version, kind, aoiId));
  } catch (err) {
    console.error("AI prompt cache read failed", err);
    return null;
  }
}

export async function setCached(
  env: Env,
  version: string,
  kind: SuggestionKind,
  aoiId: string | undefined,
  text: string,
): Promise<void> {
  try {
    await env.AI_PROMPT_CACHE.put(cacheKey(version, kind, aoiId), text);
  } catch (err) {
    console.error("AI prompt cache write failed", err);
  }
}
