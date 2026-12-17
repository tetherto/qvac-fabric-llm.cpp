const { parlerDescription: DEFAULT_PARLER_DESCRIPTION } = require('../config/defaults.json');

function isSupertonicVoiceName(value) {
  return /^(?:F|M)\d+$/i.test(value || '');
}

module.exports = { isSupertonicVoiceName, DEFAULT_PARLER_DESCRIPTION };
