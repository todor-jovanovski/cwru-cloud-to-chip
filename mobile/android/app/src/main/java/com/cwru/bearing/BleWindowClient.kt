package com.cwru.bearing

import android.bluetooth.BluetoothDevice
import android.bluetooth.BluetoothGatt
import android.bluetooth.BluetoothGattCharacteristic
import android.content.Context
import no.nordicsemi.android.ble.BleManager
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.UUID

/**
 * Nordic-BLE client that receives raw vibration windows streamed from the ESP32 and hands each
 * reassembled window to a callback (the Activity then classifies it with [TfLiteClassifier]).
 *
 * Implements the Window-characteristic reassembly described in BLE_PROTOCOL.md: int16 LE samples,
 * chunked across notifications, with a 4-byte header (seq, total_samples) on the first packet.
 */
class BleWindowClient(context: Context) : BleManager(context) {

    companion object {
        val SERVICE: UUID = UUID.fromString("6e400001-b5a3-f393-e0a9-e50e24dcca9e")
        val WINDOW_CHAR: UUID = UUID.fromString("6e400003-b5a3-f393-e0a9-e50e24dcca9e")
        val VERDICT_CHAR: UUID = UUID.fromString("6e400004-b5a3-f393-e0a9-e50e24dcca9e")
    }

    /** Called on the main thread with each fully reassembled 2048-sample window. */
    var onWindow: ((FloatArray) -> Unit)? = null
    /** Called when the ESP classifies on-chip and notifies a verdict (integrated mode). */
    var onVerdict: ((label: String, confidence: Float) -> Unit)? = null

    private var windowChar: BluetoothGattCharacteristic? = null
    private var verdictChar: BluetoothGattCharacteristic? = null

    private val assembling = ShortArray(TfLiteClassifier.WINDOW_LEN)
    private var received = 0

    override fun isRequiredServiceSupported(gatt: BluetoothGatt): Boolean {
        val svc = gatt.getService(SERVICE) ?: return false
        windowChar = svc.getCharacteristic(WINDOW_CHAR)
        verdictChar = svc.getCharacteristic(VERDICT_CHAR)
        return windowChar != null
    }

    override fun initialize() {
        requestMtu(247).enqueue()  // bigger MTU => fewer packets per window

        windowChar?.let { ch ->
            setNotificationCallback(ch).with { _, data ->
                val bytes = data.value ?: return@with
                handleWindowPacket(bytes)
            }
            enableNotifications(ch).enqueue()
        }
        verdictChar?.let { ch ->
            setNotificationCallback(ch).with { _, data ->
                val b = data.value ?: return@with
                if (b.size >= 2) {
                    val idx = b[0].toInt().coerceIn(0, TfLiteClassifier.CLASSES.size - 1)
                    val conf = (b[1].toInt() and 0xFF) / 255f
                    onVerdict?.invoke(TfLiteClassifier.CLASSES[idx], conf)
                }
            }
            enableNotifications(ch).enqueue()
        }
    }

    override fun onServicesInvalidated() {
        windowChar = null
        verdictChar = null
    }

    private fun handleWindowPacket(bytes: ByteArray) {
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        // First packet of a window carries a 4-byte header (seq, total_samples).
        if (received == 0 && bytes.size >= 4) {
            buf.short // seq (unused here)
            buf.short // total_samples (assumed WINDOW_LEN)
        }
        while (buf.remaining() >= 2 && received < assembling.size) {
            assembling[received++] = buf.short
        }
        if (received >= assembling.size) {
            val window = FloatArray(assembling.size) { assembling[it].toFloat() }
            received = 0
            onWindow?.invoke(window)
        }
    }

    fun connectTo(device: BluetoothDevice) {
        connect(device).retry(3, 100).useAutoConnect(false).enqueue()
    }
}
