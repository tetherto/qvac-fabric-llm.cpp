const readline = require('node:readline');

const INPUT_PREFIX = 'You: ';
const DEFAULT_TERMINAL_COLUMNS = 80;
const PREVIEW_MARGIN_COLUMNS = 1;
const GRAPHEMES = new Intl.Segmenter(undefined, { granularity: 'grapheme' });
const ZERO_WIDTH = /[\p{Mark}\p{Default_Ignorable_Code_Point}]/u;
const EMOJI_PRESENTATION = /\p{Emoji_Presentation}|\uFE0F|\u20E3/u;

function isWideCodePoint(code) {
  return code >= 0x1100 && (
    code <= 0x115f || code === 0x2329 || code === 0x232a ||
    (code >= 0x2e80 && code <= 0xa4cf && code !== 0x303f) ||
    (code >= 0xa960 && code <= 0xa97c) ||
    (code >= 0xac00 && code <= 0xd7a3) || (code >= 0xf900 && code <= 0xfaff) ||
    (code >= 0xfe10 && code <= 0xfe19) || (code >= 0xfe30 && code <= 0xfe6f) ||
    (code >= 0xff00 && code <= 0xff60) || (code >= 0xffe0 && code <= 0xffe6) ||
    (code >= 0x16fe0 && code <= 0x16fe4) || (code >= 0x16ff0 && code <= 0x16ff1) ||
    (code >= 0x17000 && code <= 0x18dff) || (code >= 0x1aff0 && code <= 0x1afff) ||
    (code >= 0x1b000 && code <= 0x1b2ff) || (code >= 0x1f200 && code <= 0x1f251) ||
    (code >= 0x20000 && code <= 0x3fffd));
}

function graphemeColumns(grapheme) {
  if (EMOJI_PRESENTATION.test(grapheme)) return 2;
  let columns = 0;
  for (const character of grapheme) {
    if (!ZERO_WIDTH.test(character)) columns += isWideCodePoint(character.codePointAt(0)) ? 2 : 1;
  }
  return columns;
}

function previewTail(text, available) {
  const graphemes = Array.from(GRAPHEMES.segment(text), entry => entry.segment);
  let start = graphemes.length;
  let columns = 0;
  while (start > 0) {
    const next = graphemeColumns(graphemes[start - 1]);
    if (columns + next > available) break;
    columns += next;
    --start;
  }
  return graphemes.slice(start).join('');
}

function escapeTerminalText(value) {
  return String(value ?? '').replace(/[\x00-\x09\x0b-\x1f\x7f-\x9f]/g,
    character => `\\x${character.charCodeAt(0).toString(16).padStart(2, '0')}`);
}

class TerminalView {
  constructor(output = process.stdout) {
    this.output = output;
    this.preview = false;
    this.answer = false;
    this.answerTurn = null;
    this.ready = false;
    this.lastStartupMessage = null;
  }

  clearPreview() {
    if (!this.preview) return;
    readline.cursorTo(this.output, 0);
    readline.clearLine(this.output, 0);
    this.preview = false;
  }

  finishAnswer() {
    if (this.answer) this.output.write('\n');
    this.answer = false;
  }

  showPreview(text) {
    this.clearPreview();
    if (!text || !this.output.isTTY) return;
    this.finishAnswer();
    // Keep provisional text on one physical row, even for long utterances.
    const columns = this.output.columns || DEFAULT_TERMINAL_COLUMNS;
    const rowBudget = Math.max(0, columns - PREVIEW_MARGIN_COLUMNS);
    const prefix = INPUT_PREFIX.slice(0, rowBudget);
    const available = rowBudget - prefix.length;
    const safe = escapeTerminalText(text.replace(/\n/g, ' ')).replace(/ +/g, ' ');
    this.output.write(prefix + previewTail(safe, available));
    this.preview = true;
  }

  showState(event) {
    if (event.state === 'error') {
      this.clearPreview();
      this.finishAnswer();
      this.output.write(`Error: ${escapeTerminalText(event.message)}\n`);
      return;
    }
    if (this.ready) return;
    const listening = event.state === 'listening' && event.microphone_active && event.message;
    const starting = event.state === 'loading' || event.state === 'warming';
    if (!starting && !listening) return;
    if (event.message && event.message !== this.lastStartupMessage) {
      this.output.write(`${escapeTerminalText(event.message)}\n`);
      this.lastStartupMessage = event.message;
    }
    if (listening) this.ready = true;
  }

  accept(event) {
    switch (event.type) {
      case 'transcript_partial':
        this.showPreview(event.text);
        break;
      case 'transcript':
        this.clearPreview();
        this.finishAnswer();
        if (event.text) this.output.write(`You: ${escapeTerminalText(event.text)}\n`);
        break;
      case 'assistant_text':
        this.clearPreview();
        if (!event.text) break;
        if (this.answerTurn !== event.turn) {
          this.finishAnswer();
          this.answerTurn = event.turn;
        }
        this.output.write(`${this.answer ? ' ' : 'Assistant: '}${escapeTerminalText(event.text)}`);
        this.answer = true;
        break;
      case 'turn_end':
        this.clearPreview();
        this.finishAnswer();
        break;
      case 'help':
        this.output.write(escapeTerminalText(event.text));
        break;
      case 'devices':
        this.output.write(`${escapeTerminalText(JSON.stringify(event, null, 2))}\n`);
        break;
      case 'state':
        this.showState(event);
        break;
      case 'notice':
        if (event.actionable === true && event.message) {
          this.clearPreview();
          this.finishAnswer();
          this.output.write(`${escapeTerminalText(event.message)}\n`);
        }
        break;
    }
  }

  close() {
    this.clearPreview();
    this.finishAnswer();
  }
}

module.exports = { TerminalView, escapeTerminalText };
