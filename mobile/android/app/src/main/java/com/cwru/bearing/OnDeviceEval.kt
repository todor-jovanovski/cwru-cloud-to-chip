package com.cwru.bearing

import android.content.Context
import java.io.DataInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Tier-2 measurement: run the bundled full test split through [TfLiteClassifier] ON THE PHONE and
 * compute macro-F1 + median latency: the same numbers ml/eval.py reports on PC, now measured
 * on-device. This is what fills the Tier-2 row of the results table.
 *
 * The asset `cwru_test.bin` is produced by `python -m ml.export_test_data --android-bin ...`.
 */
object OnDeviceEval {

    data class Report(
        val n: Int,
        val accuracy: Float,
        val macroF1: Float,
        val medianLatencyMs: Double,
        val confusion: Array<IntArray>,
    )

    private const val MAGIC = 0x43575255  // 'CWRU'

    fun run(context: Context, classifier: TfLiteClassifier): Report {
        val (labels, windows) = loadTestSet(context)
        val k = TfLiteClassifier.CLASSES.size
        val confusion = Array(k) { IntArray(k) }
        val latencies = DoubleArray(labels.size)

        for (i in labels.indices) {
            val t0 = System.nanoTime()
            val r = classifier.classify(windows[i])
            latencies[i] = (System.nanoTime() - t0) / 1e6
            val pred = TfLiteClassifier.CLASSES.indexOf(r.label)
            confusion[labels[i]][pred]++
        }

        var correct = 0
        for (c in 0 until k) correct += confusion[c][c]
        val accuracy = correct.toFloat() / labels.size
        val macroF1 = macroF1(confusion)
        latencies.sort()
        val median = latencies[latencies.size / 2]

        return Report(labels.size, accuracy, macroF1, median, confusion)
    }

    private fun macroF1(cm: Array<IntArray>): Float {
        val k = cm.size
        var sum = 0f
        for (c in 0 until k) {
            var tp = cm[c][c]; var fp = 0; var fn = 0
            for (j in 0 until k) {
                if (j != c) { fp += cm[j][c]; fn += cm[c][j] }
            }
            val prec = if (tp + fp == 0) 0f else tp.toFloat() / (tp + fp)
            val rec = if (tp + fn == 0) 0f else tp.toFloat() / (tp + fn)
            sum += if (prec + rec == 0f) 0f else 2 * prec * rec / (prec + rec)
        }
        return sum / k
    }

    private fun loadTestSet(context: Context): Pair<IntArray, Array<FloatArray>> {
        context.assets.open("cwru_test.bin").use { raw ->
            val din = DataInputStream(raw.buffered())
            val header = ByteArray(12)
            din.readFully(header)
            val hb = ByteBuffer.wrap(header).order(ByteOrder.LITTLE_ENDIAN)
            require(hb.int == MAGIC) { "bad magic in cwru_test.bin" }
            val n = hb.int
            val win = hb.int

            val labels = IntArray(n)
            val lb = ByteBuffer.allocate(n * 4).order(ByteOrder.LITTLE_ENDIAN)
            din.readFully(lb.array())
            for (i in 0 until n) labels[i] = lb.int

            val windows = Array(n) { FloatArray(win) }
            val rowBytes = ByteArray(win * 4)
            for (i in 0 until n) {
                din.readFully(rowBytes)
                val fb = ByteBuffer.wrap(rowBytes).order(ByteOrder.LITTLE_ENDIAN)
                for (j in 0 until win) windows[i][j] = fb.float
            }
            return labels to windows
        }
    }
}
