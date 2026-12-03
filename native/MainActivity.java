package cz.prochazka.deckflow;

import android.os.Bundle;
import android.view.WindowManager;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebSettings;
import android.webkit.WebView;
import com.getcapacitor.Bridge;
import com.getcapacitor.BridgeActivity;
import com.getcapacitor.BridgeWebViewClient;
import java.util.HashMap;
import java.util.Map;

public class MainActivity extends BridgeActivity {
    @Override
    public void onCreate(Bundle savedInstanceState) {
        registerPlugin(MidiPlugin.class);
        super.onCreate(savedInstanceState);
        // displej nezhasíná během hraní
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        Bridge bridge = getBridge();
        WebSettings ws = bridge.getWebView().getSettings();
        ws.setMediaPlaybackRequiresUserGesture(false);
        // hlavičky pro "cross-origin isolation" -> vícevláknové AI oddělování stop
        bridge.setWebViewClient(new IsolatedClient(bridge));
    }

    static class IsolatedClient extends BridgeWebViewClient {
        IsolatedClient(Bridge b) { super(b); }

        @Override
        public WebResourceResponse shouldInterceptRequest(WebView view, WebResourceRequest req) {
            WebResourceResponse r = super.shouldInterceptRequest(view, req);
            if (r == null) return null;
            Map<String, String> old = r.getResponseHeaders();
            Map<String, String> h = old == null ? new HashMap<>() : new HashMap<>(old);
            h.put("Cross-Origin-Opener-Policy", "same-origin");
            h.put("Cross-Origin-Embedder-Policy", "require-corp");
            h.put("Cross-Origin-Resource-Policy", "same-origin");
            r.setResponseHeaders(h);
            String p = req.getUrl().getPath();
            if (p != null) {
                if (p.endsWith(".mjs") || p.endsWith(".js")) r.setMimeType("application/javascript");
                else if (p.endsWith(".wasm")) r.setMimeType("application/wasm");
                else if (p.endsWith(".onnx")) r.setMimeType("application/octet-stream");
            }
            return r;
        }
    }
}
