package com.cwru.bearing

import android.os.Bundle
import android.widget.Button
import android.widget.ScrollView
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Minimal Tier-2 UI. Two things:
 *   * "Run on-device eval": classifies the bundled full test split and prints macro-F1 + median
 *     latency (the Tier-2 table numbers, measured on this phone).
 *   * Live BLE demo: connect to the ESP32, receive streamed windows, classify each and show the
 *     verdict. (Scanning/permission flow is intentionally minimal here; see README.)
 */
class MainActivity : AppCompatActivity() {

    private lateinit var classifier: TfLiteClassifier
    private lateinit var log: TextView
    private var ble: BleWindowClient? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        classifier = TfLiteClassifier(this)

        val evalButton = Button(this).apply { text = "Run on-device eval (full test set)" }
        log = TextView(this).apply { textSize = 13f; setPadding(24, 24, 24, 24) }
        val root = ScrollView(this).apply {
            addView(android.widget.LinearLayout(this@MainActivity).apply {
                orientation = android.widget.LinearLayout.VERTICAL
                addView(evalButton)
                addView(log)
            })
        }
        setContentView(root)

        evalButton.setOnClickListener { runOnDeviceEval() }

        // Live-demo wiring: once a device is connected (scanning omitted here for brevity), each
        // streamed window is classified locally and the verdict appended to the log.
        ble = BleWindowClient(this).apply {
            onWindow = { window ->
                val r = classifier.classify(window)
                appendLine("BLE window → ${r.label} (${"%.2f".format(r.confidence)})")
            }
            onVerdict = { label, conf ->
                appendLine("ESP on-chip verdict → $label (${"%.2f".format(conf)})")
            }
        }
    }

    private fun runOnDeviceEval() {
        appendLine("running on-device eval…")
        lifecycleScope.launch {
            val report = withContext(Dispatchers.Default) {
                OnDeviceEval.run(this@MainActivity, classifier)
            }
            appendLine("=== TIER 2 (this phone) ===")
            appendLine("n = ${report.n} windows")
            appendLine("accuracy   = ${"%.4f".format(report.accuracy)}")
            appendLine("macro-F1   = ${"%.4f".format(report.macroF1)}")
            appendLine("latency    = ${"%.3f".format(report.medianLatencyMs)} ms/window (median)")
            appendLine("confusion  = ${report.confusion.joinToString("\n             ") { it.joinToString(" ") }}")
        }
    }

    private fun appendLine(s: String) = runOnUiThread { log.append(s + "\n") }

    override fun onDestroy() {
        super.onDestroy()
        classifier.close()
    }
}
