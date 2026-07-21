"""
midi_output.py

Thin MIDI output wrapper used by HandChordMapper. Sends real MIDI
note-on/note-off/control-change messages via mido/python-rtmidi to a virtual
MIDI port (so any DAW or software synth on the machine can pick it up) -
this module never synthesizes audio itself.

If no MIDI backend is available (mido/python-rtmidi not installed) or no
virtual/real port can be opened (e.g. a headless machine with no MIDI
subsystem), it falls back to logging each event to the console. That keeps
the rest of the pipeline runnable and observable end-to-end even without
MIDI hardware or a loopback driver installed.

HandChordMapper only calls .note_on() / .note_off() / .control_change() on
whatever object it's given, so tests can substitute a simple in-memory
recorder instead of this class.
"""


class MidiOutput:
    def __init__(self, port_name="HandChordMapper", channel=0, verbose=True):
        self.channel = channel
        self.verbose = verbose
        self._mido = None
        self._port = None

        try:
            import mido
            self._mido = mido
        except ImportError:
            print(
                "[midi] mido is not installed; MIDI events will only be "
                "logged to the console. Install with: pip install mido python-rtmidi"
            )
            return

        self._port = self._open_port(port_name)
        if self._port is None:
            print(
                "[midi] Could not open a virtual or real MIDI output port; "
                "MIDI events will only be logged to the console."
            )

    def _open_port(self, port_name):
        try:
            return self._mido.open_output(port_name, virtual=True)
        except Exception:
            pass
        try:
            names = self._mido.get_output_names()
            if names:
                return self._mido.open_output(names[0])
        except Exception:
            pass
        return None

    def note_on(self, note, velocity=100):
        self._emit("note_on", note=int(note), velocity=int(velocity))

    def note_off(self, note):
        self._emit("note_off", note=int(note), velocity=0)

    def control_change(self, control, value):
        self._emit("control_change", control=int(control), value=int(value))

    def _emit(self, kind, **kwargs):
        if self.verbose:
            print(f"[midi] ch{self.channel} {kind} {kwargs}")
        if self._port is not None:
            msg = self._mido.Message(kind, channel=self.channel, **kwargs)
            self._port.send(msg)

    def close(self):
        if self._port is not None:
            self._port.close()
            self._port = None
