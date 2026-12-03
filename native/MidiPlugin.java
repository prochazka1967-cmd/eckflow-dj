package cz.prochazka.deckflow;

import android.content.Context;
import android.content.pm.PackageManager;
import android.media.midi.MidiDevice;
import android.media.midi.MidiDeviceInfo;
import android.media.midi.MidiManager;
import android.media.midi.MidiOutputPort;
import android.media.midi.MidiReceiver;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import com.getcapacitor.JSArray;
import com.getcapacitor.JSObject;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.CapacitorPlugin;
import java.util.HashMap;
import java.util.Map;

/** USB MIDI kontroléry (Android MIDI API) – zprávy posílá do webové části jako událost "midi". */
@CapacitorPlugin(name = "Midi")
public class MidiPlugin extends Plugin {
    private MidiManager mm;
    private final Map<Integer, MidiDevice> open = new HashMap<>();
    private final Map<Integer, String> names = new HashMap<>();
    private final Handler h = new Handler(Looper.getMainLooper());
    private boolean cbRegistered = false;

    @PluginMethod
    public void start(PluginCall call) {
        if (!getContext().getPackageManager().hasSystemFeature(PackageManager.FEATURE_MIDI)) { call.reject("Zařízení nepodporuje MIDI"); return; }
        mm = (MidiManager) getContext().getSystemService(Context.MIDI_SERVICE);
        if (mm == null) { call.reject("MIDI služba není dostupná"); return; }
        for (MidiDeviceInfo info : mm.getDevices()) openDevice(info);
        if (!cbRegistered) {
            cbRegistered = true;
            mm.registerDeviceCallback(new MidiManager.DeviceCallback() {
                @Override public void onDeviceAdded(MidiDeviceInfo info) { openDevice(info); }
                @Override public void onDeviceRemoved(MidiDeviceInfo info) {
                    MidiDevice d = open.remove(info.getId()); names.remove(info.getId());
                    try { if (d != null) d.close(); } catch (Exception ignored) { }
                    sendDevices();
                }
            }, h);
        }
        call.resolve(deviceObj());
    }

    private void openDevice(final MidiDeviceInfo info) {
        if (info.getOutputPortCount() == 0 || open.containsKey(info.getId())) return;
        mm.openDevice(info, device -> {
            if (device == null) return;
            open.put(info.getId(), device);
            Bundle p = info.getProperties();
            String n = p.getString(MidiDeviceInfo.PROPERTY_NAME);
            if (n == null) n = p.getString(MidiDeviceInfo.PROPERTY_PRODUCT, "MIDI " + info.getId());
            names.put(info.getId(), n);
            for (int i = 0; i < info.getOutputPortCount(); i++) {
                MidiOutputPort port = device.openOutputPort(i);
                if (port != null) port.connect(new Receiver());
            }
            sendDevices();
        }, h);
    }

    private JSObject deviceObj() {
        JSObject o = new JSObject(); JSArray a = new JSArray();
        for (String n : names.values()) a.put(n);
        o.put("names", a); return o;
    }
    private void sendDevices() { notifyListeners("devices", deviceObj()); }

    private class Receiver extends MidiReceiver {
        private int status = 0; private final int[] buf = new int[3]; private int n = 0, need = 0;
        @Override public void onSend(byte[] msg, int offset, int count, long timestamp) {
            for (int i = offset; i < offset + count; i++) {
                int b = msg[i] & 0xFF;
                if (b >= 0xF8) continue;                 // real-time (clock…)
                if (b >= 0xF0) { status = 0; n = 0; continue; } // sysex / system common – ignorujeme
                if (b >= 0x80) { status = b; n = 0; buf[n++] = b; int t = b & 0xF0; need = (t == 0xC0 || t == 0xD0) ? 2 : 3; continue; }
                if (status == 0) continue;
                if (n == 0) buf[n++] = status;           // running status
                buf[n++] = b;
                if (n >= need) { emit(n); n = 0; }
            }
        }
        private void emit(int len) {
            JSObject o = new JSObject(); JSArray a = new JSArray();
            for (int k = 0; k < len; k++) a.put(buf[k]);
            o.put("data", a);
            notifyListeners("midi", o);
        }
    }
}
