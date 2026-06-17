package com.cwru.bearing

import android.content.Context
import org.tensorflow.lite.Interpreter
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.sqrt

/**
 * Runs the full-int8 bearing-fault model on-device: the same `.tflite` the PC `eval.py` scored,
 * so Tier-2 numbers are comparable to the reference by construction.
 *
 * Preprocessing mirrors the training/serving pipeline exactly:
 *   1. per-window z-normalization (zero mean, unit variance): see ml/data/windowing.py
 *   2. quantize the normalized floats to int8 with the model's input (scale, zeroPoint)
 * Output is dequantized int8 logits, then argmax → class + softmax confidence.
 */
class TfLiteClassifier(context: Context, modelAsset: String = "cwru_esp_int8.tflite") {

    companion object {
        val CLASSES = arrayOf("normal", "inner_race", "outer_race", "ball")
        const val WINDOW_LEN = 2048
        private const val EPS = 1e-8f
    }

    data class Result(val label: String, val confidence: Float, val probs: FloatArray)

    private val interpreter: Interpreter
    private val inScale: Float
    private val inZeroPoint: Int
    private val outScale: Float
    private val outZeroPoint: Int

    init {
        val model = context.assets.openFd(modelAsset).use { fd ->
            fd.createInputStream().channel.map(
                java.nio.channels.FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength
            )
        }
        interpreter = Interpreter(model, Interpreter.Options().apply { numThreads = 2 })

        val inT = interpreter.getInputTensor(0).quantizationParams()
        val outT = interpreter.getOutputTensor(0).quantizationParams()
        inScale = inT.scale; inZeroPoint = inT.zeroPoint
        outScale = outT.scale; outZeroPoint = outT.zeroPoint
    }

    /** Classify one raw 2048-sample vibration window. */
    fun classify(rawWindow: FloatArray): Result {
        require(rawWindow.size == WINDOW_LEN) { "expected $WINDOW_LEN samples, got ${rawWindow.size}" }

        // 1) per-window z-normalization
        var mean = 0f
        for (v in rawWindow) mean += v
        mean /= WINDOW_LEN
        var varSum = 0f
        for (v in rawWindow) { val d = v - mean; varSum += d * d }
        val std = sqrt(varSum / WINDOW_LEN) + EPS

        // 2) quantize to int8 into the input buffer
        val input = ByteBuffer.allocateDirect(WINDOW_LEN).order(ByteOrder.nativeOrder())
        for (v in rawWindow) {
            val norm = (v - mean) / std
            var q = Math.round(norm / inScale) + inZeroPoint
            if (q < -128) q = -128 else if (q > 127) q = 127
            input.put(q.toByte())
        }
        input.rewind()

        // 3) invoke
        val output = ByteBuffer.allocateDirect(CLASSES.size).order(ByteOrder.nativeOrder())
        interpreter.run(input, output)
        output.rewind()

        // 4) dequantize logits, softmax for a confidence number
        val logits = FloatArray(CLASSES.size) { (output.get().toInt() - outZeroPoint) * outScale }
        val probs = softmax(logits)
        var best = 0
        for (i in 1 until probs.size) if (probs[i] > probs[best]) best = i
        return Result(CLASSES[best], probs[best], probs)
    }

    fun close() = interpreter.close()

    private fun softmax(x: FloatArray): FloatArray {
        val max = x.max()
        var sum = 0f
        val e = FloatArray(x.size) { Math.exp((x[it] - max).toDouble()).toFloat().also { v -> sum += v } }
        for (i in e.indices) e[i] /= sum
        return e
    }
}
