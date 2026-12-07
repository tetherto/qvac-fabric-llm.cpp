const readline = require('node:readline');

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
    const columns = this.output.columns || 80;
    const available = Math.max(1, columns - 'You: '.length - 1);
    const characters = Array.from(escapeTerminalText(text.replace(/\n/g, ' ')).replace(/ +/g, ' '));
    const tail = characters.slice(-available).join('');
    this.output.write(`You: ${tail}`);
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
    }
  }

  close() {
    this.clearPreview();
    this.finishAnswer();
  }
}

module.exports = { TerminalView, escapeTerminalText };
