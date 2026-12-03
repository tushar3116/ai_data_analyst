/**
 * Defensively normalize any chat answer payload so raw framework objects,
 * content-block arrays, or dicts are never shown directly in the UI.
 */
export function normalizeChatAnswer(raw) {
  if (raw === null || raw === undefined) {
    return '';
  }

  if (typeof raw === 'string') {
    const trimmed = raw.trim();
    // Guard against stringified JSON array of Gemini content blocks
    if (trimmed.startsWith('[') && trimmed.endsWith(']') && trimmed.includes('"type"')) {
      try {
        const parsed = JSON.parse(trimmed);
        const extracted = normalizeChatAnswer(parsed);
        if (extracted) return extracted;
      } catch {
        // Ignore parse failure and render as normal string
      }
    }
    return trimmed;
  }

  if (typeof raw === 'number' || typeof raw === 'boolean') {
    return String(raw);
  }

  if (Array.isArray(raw)) {
    return raw
      .map((item) => normalizeChatAnswer(item))
      .filter(Boolean)
      .join('\n\n')
      .trim();
  }

  if (typeof raw === 'object') {
    const blockType = String(raw.type || '').toLowerCase();
    if (blockType === 'thinking' || blockType === 'reasoning') {
      return '';
    }
    for (const key of ['text', 'output_text', 'answer', 'output', 'content', 'message']) {
      if (raw[key] !== undefined && raw[key] !== null) {
        const extracted = normalizeChatAnswer(raw[key]);
        if (extracted) return extracted;
      }
    }
    return '';
  }

  return String(raw);
}
