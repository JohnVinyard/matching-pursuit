// Web MIDI input: play the energy plane from an MPC-style 4x4 pad controller.
//
//   pad 1..16 -> layer-1 node 1..16 (an 8-node instrument uses pads 1..8)
//   velocity  -> how hard the node is struck, and the level it's held at
//   pressure  -> (channel or per-note aftertouch) the held level, which is
//                what drives the continuous excitation modes
//
// Only channel 10 is listened to, on every connected input. Like the other
// input modes, it reaches the synth only through window.DHOSynth.

const CHANNEL = 10;
const PAD_COUNTS = [8, 16]; // instrument sizes the pads can play

// Pad 1..16 -> MIDI note. Akai's two common factory layouts; their notes
// overlap, so which one a controller uses can't be told from a single hit.
const LAYOUTS = {
  chromatic: Array.from({ length: 16 }, (_, i) => 36 + i),
  classic: [37, 36, 42, 82, 40, 38, 46, 44, 48, 47, 45, 43, 49, 55, 51, 53],
};

const MESSAGE_NAMES = {
  0x80: 'note off', 0x90: 'note on', 0xa0: 'poly pressure', 0xb0: 'CC',
  0xc0: 'program', 0xd0: 'channel pressure', 0xe0: 'pitch bend',
};

function formatMessage(data) {
  const [status, ...rest] = data;
  if (status >= 0xf0) {
    const hex = Array.from(data.slice(0, 12), (b) => b.toString(16).padStart(2, '0')).join(' ');
    return `system ${hex}${data.length > 12 ? '…' : ''}`;
  }
  return `ch ${(status & 0x0f) + 1} ${MESSAGE_NAMES[status & 0xf0] ?? status} ${rest.join(' ')}`;
}

let session = null;

// Resolves once MIDI access is granted; rejects with a displayable message.
// `getLayout` returns a key of LAYOUTS; `onStatus` gets a line of text
// whenever there's something new to show. `log` (temporary, for debugging)
// gets a line for every message received, before any filtering, saying what
// was done with it.
export async function startMidi({ getLayout, onStatus, log = () => {} }) {
  if (session) return;
  if (!navigator.requestMIDIAccess) {
    throw new Error("This browser doesn't support MIDI. Try Chrome, Edge or Firefox.");
  }
  let access;
  try {
    access = await navigator.requestMIDIAccess();
  } catch (err) {
    throw new Error(`Couldn't get MIDI access (${err.message || err}).`);
  }

  const bridge = window.DHOSynth;
  const plane = bridge.planes.energyPlane;
  const held = new Map(); // pointer id -> the input it came from

  function release(id) {
    if (held.delete(id)) plane.clearPointer(id);
  }

  // Returns what was done with the message, for the log.
  function onMessage(input, data) {
    const [status, note, value] = data;
    const type = status & 0xf0;
    if (type === 0xf0) return 'ignored: system message';
    if ((status & 0x0f) !== CHANNEL - 1) return `ignored: not channel ${CHANNEL}`;

    // One controller can show up as several ports that repeat each other (an
    // MPC Studio has three), so a held note belongs to the port it first came
    // from, and other ports' copies of it are ignored.
    const id = `midi-${note}`;
    if (type !== 0xd0 && held.has(id) && held.get(id) !== input) return 'ignored: held on another port';

    if (type === 0x90 && value > 0) {
      const n = bridge.state.n1;
      const pad = LAYOUTS[getLayout()].indexOf(note);
      if (!PAD_COUNTS.includes(n)) {
        onStatus(`Pads need 8 or 16 nodes per layer (this has ${n}).`);
        return `ignored: ${n} nodes`;
      }
      if (pad < 0) {
        onStatus(`Note ${note} isn't in this pad layout.`);
        return `ignored: not in ${getLayout()} layout`;
      }
      if (pad >= n) {
        onStatus(`Pad ${pad + 1} is unused with ${n} nodes.`);
        return `ignored: pad ${pad + 1} of ${n}`;
      }
      held.set(id, input);
      plane.press(id, (pad + 0.5) / n, value / 127);
      onStatus(`Pad ${pad + 1}, note ${note}, velocity ${value}`);
      return `pressed node ${pad + 1} (${bridge.state.excitationMode}, audio ${bridge.getAudioContext()?.state ?? 'none'})`;
    }
    if (type === 0x80 || type === 0x90) {
      if (!held.has(id)) return 'ignored: not held';
      release(id); // a note-on at velocity 0 is a note-off
      return 'released';
    }
    if (type === 0xa0) {
      plane.setLevel(id, value / 127);
      return 'pressure';
    }
    if (type === 0xd0) {
      // channel pressure: one value (the first data byte) for every held pad
      for (const [heldId, from] of held) {
        if (from === input) plane.setLevel(heldId, note / 127);
      }
      return 'pressure';
    }
    return 'ignored: not a pad message';
  }

  function receive(input, data) {
    let result;
    try {
      result = onMessage(input, data);
    } catch (err) {
      result = `error: ${err.message}`;
      throw err;
    } finally {
      // clock and active sensing arrive constantly and would bury the rest
      if (data[0] !== 0xf8 && data[0] !== 0xfe) log(`${input.name}: ${formatMessage(data)} → ${result}`);
    }
  }

  // (re)listens to every input, and lets go of pads on any that went away
  function syncInputs() {
    const inputs = [...access.inputs.values()].filter((i) => i.state === 'connected');
    for (const input of inputs) {
      input.onmidimessage = (e) => receive(input, e.data);
    }
    for (const [id, from] of [...held]) {
      if (from.state !== 'connected') release(id);
    }
    return inputs;
  }

  function describe(inputs) {
    onStatus(inputs.length
      ? `Listening on channel ${CHANNEL}: ${inputs.map((i) => i.name).join(', ')}`
      : 'No MIDI devices found. Plug one in and it will be picked up.');
  }

  // Attaching a handler opens its port, which is itself a state change, so
  // only a change in which devices are there is worth reporting.
  let known = null;
  function refresh() {
    const inputs = syncInputs();
    const ids = inputs.map((i) => i.id).join();
    if (ids === known) return;
    known = ids;
    describe(inputs);
  }
  access.onstatechange = (e) => {
    if (e.port?.type === 'input') log(`${e.port.name}: port ${e.port.state}, ${e.port.connection}`);
    refresh();
  };

  session = {
    stop() {
      access.onstatechange = null;
      for (const input of access.inputs.values()) {
        input.onmidimessage = null;
        input.close();
      }
      for (const id of [...held.keys()]) release(id);
    },
  };
  refresh();
  // Listening opens a port implicitly but hides any failure, such as another
  // program holding it, so ask again out loud.
  for (const input of access.inputs.values()) {
    input.open().then(
      () => log(`${input.name}: listening`),
      (err) => log(`${input.name}: couldn't open (${err.message || err})`),
    );
  }
}

export function stopMidi() {
  session?.stop();
  session = null;
}
